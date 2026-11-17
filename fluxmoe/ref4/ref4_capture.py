"""Capture native PP2 forwards on the frozen PP1 InputBatch history."""

import json
import os
from pathlib import Path

from fluxmoe.ref4.ref4_capture_base import (
    _Capture, _identity, _require, _sha, _write_json, fence, validate_fences,
)


BLOCK_SIZE = 16
LAYER_PAGE_BYTES = 4 * BLOCK_SIZE * 256 * 2
GPU_BLOCKS = 10240


class ReferenceCapture(_Capture):
    def __init__(self, worker, directory, requests, checkpoints, output_tokens,
                 anchors, layout, blocks):
        import torch

        self.trace = Path(layout).open()
        self.expected_layout = None
        self.blocks = blocks
        self.anchors = {}
        self.pending_pages = {}
        self.pages = []
        for row in anchors:
            self.anchors.setdefault(row["step"], []).append(row)
        self.cache_tensors = {}
        try:
            super().__init__(worker, directory, requests, checkpoints, output_tokens,
                             [{k: r[k] for k in ("request_id", "input_position")} for r in anchors])
            _require(self.runner.kv_cache_config.num_blocks == GPU_BLOCKS
                     and self.runner.vllm_config.kv_transfer_config is None,
                     "reference requires the 5 GiB per-rank resident KV pool")
            self.kv_directory = self.directory / "kv"
            self.kv_directory.mkdir()
            with torch.inference_mode():
                for tensor in self.cache_tensors.values():
                    _require(tensor.shape[0] == GPU_BLOCKS, "resident KV block allocation differs")
                    tensor.zero_()
            torch.cuda.synchronize(worker.device)
        except BaseException:
            self.close()
            raise

    def restore_positions(self):
        return {row["request_id"]: row["input_position"] for row in self.anchors.get(self.step, ())}

    def _prepare_inputs(self, original):
        import torch

        prepare = super()._prepare_inputs(original)

        def wrapped(scheduler_output, batch_req_state, batch_desc):
            row = json.loads(next(self.trace))
            expected_rows = row["rows"]
            ids = [entry["request_id"] for entry in expected_rows]
            _require(row["step"] == self.step and batch_req_state.req_ids == ids
                     and batch_req_state.num_scheduled_tokens.tolist() ==
                         [entry["end"] - entry["start"] for entry in expected_rows],
                     "native PP2 request sorting or query counts differ")
            request_state = self.runner.req_states
            for req_idx, entry in zip(batch_req_state.idx_mapping_np, expected_rows, strict=True):
                index = int(req_idx)
                _require(int(request_state.num_computed_tokens_np[index]) == entry["start"],
                         "native scheduler's CPU position differs")
                request_state.num_computed_tokens.stage_write_elem(index, entry["start"])
            request_state.num_computed_tokens.apply_write()
            batch = prepare(scheduler_output, batch_req_state, batch_desc)
            _require(batch.num_tokens_after_padding == row["padded_tokens"]
                     and batch.num_tokens == row["num_tokens"],
                     "native PP2 token extent or padding differs")
            # Force the previously emitted history while evaluating independent
            # BF16 weights and the native sampler at each recorded position.
            ids_on_device = torch.tensor(row["token_ids"], dtype=batch.input_ids.dtype,
                                         device=batch.input_ids.device)
            batch.input_ids.copy_(ids_on_device)
            self.expected_layout = row
            return batch
        return wrapped

    def _attach_layer_hooks(self, index, layer, attention):
        from vllm.model_executor.layers.attention.attention import get_attention_context

        super()._attach_layer_hooks(index, layer, attention)
        self.cache_tensors[index] = attention.kv_cache

        def after_attention(module, _args, _output):
            anchors = self.anchors.get(self.step)
            if self.frame is None or not anchors:
                return
            metadata, owner, cache, _ = get_attention_context(module.layer_name)
            _require(owner is module and cache is self.cache_tensors[index]
                     and type(metadata).__name__ == "TritonAttentionMetadata"
                     and metadata.causal is True and not metadata.use_cascade
                     and metadata.rswa_window is None and metadata.mm_prefix_range is None
                     and module.impl.sliding_window == (-1, -1),
                     "resident page is outside actual full causal Triton attention")
            layout = self.frame["layout"]
            rows = {row["request_id"]: (i,row) for i,row in enumerate(layout["rows"])}
            for anchor in anchors:
                rid = anchor["request_id"]
                row_idx, row = rows[rid]
                logical = anchor["logical_block"]
                block = self.blocks[rid][logical]
                begin, end = self.frame["host_starts"][row_idx:row_idx + 2]
                key = (rid,index)
                _require(key not in self.pending_pages and row["start"] == anchor["input_position"]
                         and (logical + 1) * BLOCK_SIZE <= row["start"],
                         "duplicate or misbound resident attention witness")
                self.pending_pages[key] = (
                    metadata.query_start_loc[row_idx:row_idx + 2].detach().clone(),
                    metadata.seq_lens[row_idx].detach().clone(),
                    metadata.block_table[row_idx,logical].detach().clone(),
                    metadata.slot_mapping[begin:end].detach().clone(),
                    cache[block].detach().clone(),
                    (begin,end), row["end"], block,
                )
        self.handles.append(attention.register_forward_hook(after_attention))

    def _commit_step(self):
        import torch

        anchors = self.anchors.get(self.step, ())
        actual = self.frame["layout"]
        super()._commit_step()
        _require(actual == self.expected_layout, "actual PP2 device InputBatch differs from PP1 replay")
        for anchor in anchors:
            rid = anchor["request_id"]
            pieces = []
            for layer in self.layers:
                starts, length, table, slots, page, expected_starts, expected_len, block = (
                    self.pending_pages.pop((rid,layer))
                )
                actual_slots = slots.cpu().tolist()
                _require(tuple(starts.cpu().tolist()) == expected_starts
                         and int(length.cpu()) == expected_len and int(table.cpu()) == block
                         and len(actual_slots) == expected_starts[1] - expected_starts[0]
                         and all(slot >= 0 and slot // BLOCK_SIZE != block for slot in actual_slots),
                         "actual resident attention did not read the bound historical block")
                payload = page.cpu().contiguous().view(torch.uint8).numpy().tobytes()
                _require(len(payload) == LAYER_PAGE_BYTES, "unexpected resident KV page size")
                pieces.append(payload)
            path = self.kv_directory / f"{rid}.bin"
            with path.open("xb") as f:
                f.write(b"".join(pieces))
                f.flush()
                os.fsync(f.fileno())
            self.pages.append(dict(anchor, file=path.name, sha256=_sha(path), bytes=path.stat().st_size,
                                   layers=list(self.layers), physical_block=block))
        _require(not self.pending_pages, "uncommitted resident attention witness")
        self.expected_layout = None

    def finish(self):
        result = super().finish()
        _require(next(self.trace, None) is None
                 and len(self.pages) == sum(map(len,self.anchors.values()))
                 and self.expected_layout is None, "incomplete reference trace or resident KV evidence")
        _write_json(self.directory / "kv-pages.json", self.pages)
        return dict(result, resident_history_pages=len(self.pages))

    def close(self):
        if getattr(self, "layout_stream", None) is not None and not self.layout_stream.closed:
            super().close()
        self.trace.close()


def install(worker, directory, requests, checkpoints, output_tokens, anchors, layout, blocks):
    capture = ReferenceCapture(worker, directory, requests, checkpoints, output_tokens, anchors, layout, blocks)
    worker._ref4_capture = capture
    return dict(capture.identity, pp_sample_queue=capture.pp_cadence,
                resident_kv_blocks=GPU_BLOCKS, model_resident_bf16=True)


def finish(worker):
    capture = worker._ref4_capture
    try:
        return capture.finish()
    finally:
        capture.close()
        del worker._ref4_capture
