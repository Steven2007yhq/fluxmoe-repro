"""Two-rank long method InputBatch and numeric checkpoint capture."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re


VOCAB_SIZE = 32000
HIDDEN_SIZE = 4096
TP_SIZE = 2
PP_SIZE = 1
LAYERS_PER_STAGE = 32
RANKS = tuple(range(TP_SIZE * PP_SIZE))
MAX_EVIDENCE_PER_RANK = 640 * 2**20
STAGES = (
    "layer_input", "input_norm", "attention_output", "post_attention_norm",
    "moe_output", "layer_output", "attention_kernel",
)
STRICT_TOLERANCE = (1e-5, 1e-5)
ATTENTION_TOLERANCE = (0.001, 0.01)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, document):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _layout_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _request_table(requests):
    table = {row["request_id"]: tuple(row["prompt_token_ids"]) for row in requests}
    _require(len(table) == len(requests) > 0 and all(table.values()),
             "unique request IDs and nonempty prompts required")
    return table


def _external_id(internal_id, requests):
    _require(internal_id in requests, f"unbound actual vLLM request ID {internal_id!r}")
    return internal_id


def _target_positions(requests, checkpoints, output_tokens, anchors):
    _require(tuple(checkpoints) == tuple(sorted(set(checkpoints)))
             and checkpoints and 1 <= checkpoints[0] <= checkpoints[-1] <= output_tokens,
             "invalid output ordinal checkpoints")
    targets = {(request, len(prompt) + ordinal - 2)
               for request, prompt in requests.items() for ordinal in checkpoints}
    restore = set()
    for anchor in anchors:
        request = anchor["request_id"]
        position = anchor["input_position"]
        _require(request in requests and type(position) is int
                 and len(requests[request]) <= position <= len(requests[request]) + output_tokens - 2,
                 f"restored history anchor must belong to an actual decode position: {anchor!r}")
        restore.add((request, position))
    _require(len(restore) == len(anchors)
             and len({request for request, _ in restore}) == len(restore),
             "one first restore anchor per request required")
    return targets, restore


def _identity(worker):
    import torch
    from vllm.distributed.parallel_state import (
        get_dp_group, get_ep_group, get_pp_group, get_tp_group,
    )

    rank = torch.distributed.get_rank()
    pp, tp, ep, dp = get_pp_group(), get_tp_group(), get_ep_group(), get_dp_group()
    _require(torch.distributed.get_world_size() == len(RANKS)
             and (pp.world_size, tp.world_size, ep.world_size, dp.world_size) == (1, 2, 2, 1)
             and rank == pp.rank_in_group * TP_SIZE + tp.rank_in_group,
             "TP2/PP1/EP2/DP1 rank layout differs")
    device = torch.cuda.current_device()
    uuid = str(torch.cuda.get_device_properties(device).uuid).lower().removeprefix("gpu-")
    _require(re.fullmatch(r"[a-f0-9-]{36}", uuid), "worker CUDA UUID unavailable")
    return dict(rank=rank, pp_rank=pp.rank_in_group, tp_rank=tp.rank_in_group,
                ep_rank=ep.rank_in_group, pid=os.getpid(), uuid="GPU-" + uuid,
                device_index=device)


def fence(worker):
    """Wait original PP send handles and the device, outside the forward loop."""
    import torch

    runner = worker.model_runner
    _require(runner.execute_model_state is None and runner.req_states.num_reqs == 0,
             "cannot fence unfinished requests")
    handles = getattr(worker, "_pp_send_work", [])
    _require(not handles, "PP1 acquired unexpected PP sends")
    torch.cuda.synchronize(worker.device)
    return dict(_identity(worker), pp_handles_waited=len(handles),
                pending_pp_handles=0, pending_pp_sampled_tokens=0,
                device_synchronized=True)


def validate_fences(fences, gpu_uuids, initial=None):
    """Require a real device-completion receipt from each expected live rank."""
    rows = sorted(fences, key=lambda row: row["rank"])
    _require(tuple(row["rank"] for row in rows) == RANKS
             and len(gpu_uuids) == len(RANKS) == len(set(gpu_uuids))
             and len({row["pid"] for row in rows}) == len(RANKS),
             "two distinct worker completion receipts required")
    for rank, (row, uuid) in enumerate(zip(rows, gpu_uuids, strict=True)):
        _require(row["uuid"].lower() == uuid.lower()
                 and (row["pp_rank"], row["tp_rank"], row["ep_rank"])
                 == (rank // TP_SIZE, rank % TP_SIZE, rank % TP_SIZE)
                 and row["device_synchronized"] is True and row["pending_pp_handles"] == 0
                 and row["pending_pp_sampled_tokens"] == 0,
                 f"rank {rank} worker binding or completion differs")
    if initial is not None:
        initial_by_rank = {row["rank"]: row for row in initial}
        _require(set(initial_by_rank) == set(RANKS) and len(initial) == len(RANKS)
                 and all(all(row[field] == initial_by_rank[row["rank"]][field]
                             for field in ("pid", "uuid", "device_index", "pp_rank", "tp_rank", "ep_rank"))
                         for row in rows),
                 "completion fence did not run in the original two workers")
    return rows


class _Capture:
    def __init__(self, worker, directory, requests, checkpoints, output_tokens, anchors):
        import torch

        self.runner = worker.model_runner
        self.model = self.runner.model
        self.identity = _identity(worker)
        self.rank = self.identity["rank"]
        self.layers = tuple(range(
            self.identity["pp_rank"] * LAYERS_PER_STAGE,
            (self.identity["pp_rank"] + 1) * LAYERS_PER_STAGE,
        ))
        self.requests = _request_table(requests)
        self.checkpoints, self.expected_anchors = _target_positions(
            self.requests, checkpoints, output_tokens, anchors or [],
        )
        self.discover_anchors = anchors is None
        self.live_anchors = set()
        self.directory = Path(directory) / f"rank{self.rank}"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.layout_path = self.directory / "layout.jsonl"
        self.sample_path = self.directory / "samples.jsonl"
        self.layout_stream = None
        self.sample_stream = None
        self.bytes_written = 0
        self.step = 0
        self.completed_positions = set()
        self.internal_ids = {}
        self.batch = None
        self.frame = None
        self.handles = []
        self.patches = []
        self.capture_actual_logits = False

        try:
            self.layout_stream = self.layout_path.open("x", encoding="utf-8")
            self.sample_stream = self.sample_path.open("x", encoding="utf-8")
            _require(worker.use_v2_model_runner and self.model.__class__.__name__ == "MixtralForCausalLM"
                     and self.runner.batch_sharder is None
                     and self.runner.vllm_config.scheduler_config.async_scheduling is False
                     and self.runner.num_speculative_steps == 0
                     and self.model.config.vocab_size == VOCAB_SIZE
                     and self.model.config.hidden_size == HIDDEN_SIZE
                     and self.model.config.num_hidden_layers == len(RANKS) * LAYERS_PER_STAGE // TP_SIZE
                     and self.model.model.start_layer == self.layers[0]
                     and self.model.model.end_layer == self.layers[-1] + 1
                     and hasattr(self.model, "_fluxmoe_controller"),
                     "loaded model is outside the two-rank static BF16 Mixtral contract")
            _require(self.runner.execute_model_state is None and self.runner.req_states.num_reqs == 0,
                     "must install capture before real admission, after warmup request cleanup")
            layout = self.runner.vllm_config.cache_config.kv_cache_layout
            _require(layout == "LBHNC", f"expected LBHNC KV cache layout, observed {layout!r}")
            self.layer_layouts = {}
            for layer_index in self.layers:
                layer = self.model.model.layers[layer_index]
                attention = layer.self_attn.attn
                cache = attention.kv_cache
                _require(attention.impl.__class__.__name__ == "TritonAttentionImpl"
                         and cache.dtype == torch.bfloat16 and cache.ndim == 4
                         and tuple(cache.shape[1:]) == (4, 16, 256),
                         f"unexpected BF16 Triton KV cache on layer {layer_index}")
                self.layer_layouts[str(layer_index)] = dict(
                    shape=list(cache.shape), stride=list(cache.stride()),
                    storage_offset=cache.storage_offset(), dtype=str(cache.dtype),
                )
                self._attach_layer_hooks(layer_index, layer, attention)
            self.handles.append(self.model.register_forward_pre_hook(self._begin_forward))
            self._patch(self.runner, "prepare_inputs", self._prepare_inputs)
            self._patch(self.runner, "sample_tokens", self._sample_tokens)
            if self.identity["pp_rank"] == PP_SIZE - 1:
                self._patch(self.runner, "sample", self._sample)
                self._patch(self.model, "compute_logits", self._compute_logits)
            torch.cuda.synchronize(worker.device)
            self.pp_cadence = dict(before=0, after=0, invalidated_warmup_slots=0)
        except BaseException:
            self.close()
            raise

    def _patch(self, target, name, wrapper):
        # Restore the original descriptor lookup when the member was inherited.
        local = vars(target).get(name)
        had_local = name in vars(target)
        original = getattr(target, name)
        self.patches.append((target, name, had_local, local))
        setattr(target, name, wrapper(original))

    def _attach_layer_hooks(self, index, layer, attention):
        def pre_hook(_module, args, kwargs):
            hidden = kwargs.get("hidden_states") if "hidden_states" in kwargs else args[1]
            self._capture_value(index, "layer_input", hidden)

        def output_hook(stage):
            def record(_module, _args, output):
                value = output[0] if isinstance(output, tuple) else output
                self._capture_value(index, stage, value)
            return record

        self.handles.append(layer.register_forward_pre_hook(pre_hook, with_kwargs=True))
        for module, stage in (
            (layer.input_layernorm, "input_norm"),
            (layer.self_attn, "attention_output"),
            (attention, "attention_kernel"),
            (layer.post_attention_layernorm, "post_attention_norm"),
            (layer.block_sparse_moe, "moe_output"),
            (layer, "layer_output"),
        ):
            self.handles.append(module.register_forward_hook(output_hook(stage)))

    def _prepare_inputs(self, original):
        def wrapped(scheduler_output, batch_req_state, batch_desc):
            batch = original(scheduler_output, batch_req_state, batch_desc)
            _require(self.batch is None and self.frame is None,
                     "next actual InputBatch arrived before prior sampled step committed")
            self.batch = batch
            return batch
        return wrapped

    def _begin_forward(self, _module, _args):
        import torch

        batch = self.batch
        if batch is None:
            return
        _require(self.frame is None and batch.num_draft_tokens == 0
                 and batch.num_reqs == len(batch.req_ids)
                 and batch.num_reqs_after_padding == batch.num_reqs
                 and not batch.has_structured_output_reqs,
                 "unexpected padded requests, speculative or structured generation")
        from fluxmoe.tp2pp1.pp1_long_witness import pending_read_requests

        live_restores = pending_read_requests()
        total = batch.num_tokens
        starts = batch.query_start_loc_np[:batch.num_reqs + 1].tolist()
        _require(starts[0] == 0 and starts[-1] == total > 0 and batch.num_tokens_after_padding <= 128,
                 "actual InputBatch query or padding layout differs")
        device_inputs = tuple(t.detach().clone() for t in (
            batch.query_start_loc[:batch.num_reqs + 1], batch.seq_lens,
            batch.input_ids, batch.positions, batch.logits_indices,
        ))
        rows, selections, extra_logits = [], [], []
        for index, internal_id in enumerate(batch.req_ids):
            request = _external_id(internal_id, self.requests)
            _require(self.internal_ids.setdefault(request, internal_id) == internal_id,
                     f"request epoch changed within engine: {request}")
            begin, end = starts[index:index + 2]
            position = int(batch.num_computed_tokens_np[index])
            count = end - begin
            prefill_len = int(batch.prefill_len_np[index])
            seq_len = position + count
            _require(count == int(batch.num_scheduled_tokens[index]) > 0,
                     f"actual scheduled positions differ for {request}")
            rows.append(dict(request_id=request, start=position, end=seq_len,
                             is_prefilling=bool(batch.is_prefilling_np[index]),
                             prefill_len=prefill_len))
            checkpoint = (request, seq_len - 1)
            checkpoint_label = ("checkpoint", *checkpoint)
            if (checkpoint in self.checkpoints and seq_len >= prefill_len
                    and checkpoint_label not in self.completed_positions):
                selections.append((end - 1, index, checkpoint_label))
            if internal_id in live_restores and all(k[0] != request for k in self.live_anchors):
                anchor = (request, live_restores[internal_id])
                _require(anchor[1] == position and position >= len(self.requests[request]),
                         "native restored read did not start at an actual decode-history query")
                _require(self.discover_anchors or anchor in self.expected_anchors,
                         f"reference observed a different first native restore: {anchor!r}")
                self.live_anchors.add(anchor)
                # The anchor can be the first row of a resumed multi-token
                # query. Read the actual sampler logits on single-token steps.
                selections.append((begin, index if begin == end - 1 else None,
                                   ("restore", *anchor)))
                if begin != end - 1:
                    extra_logits.append(begin)
        selections.sort(key=lambda selection: selection[0])
        _require(len({selection[2] for selection in selections}) == len(selections),
                 "duplicate sampled semantic positions in one step")
        payload_indices = None
        if selections:
            payload_indices = torch.tensor([row for row, _, _ in selections],
                                           dtype=torch.long, device=batch.input_ids.device)
        self.frame = dict(
            layout=dict(step=self.step, rows=rows, num_tokens=total, padded_tokens=batch.num_tokens_after_padding),
            device_inputs=device_inputs, host_starts=starts,
            indices=payload_indices, labels=[key for _, _, key in selections],
            last_logits=[(slot, sample_index)
                         for slot, (_, sample_index, _) in enumerate(selections)
                         if sample_index is not None],
            extra_logits=extra_logits, arrays={}, logits={},
        )

    def _capture_value(self, layer, stage, value):
        import torch

        frame = self.frame
        if frame is None or not frame["labels"]:
            return
        key = f"L{layer:02d}_{stage}"
        _require(key not in frame["arrays"] and value.dtype == torch.bfloat16
                 and value.shape[0] == frame["layout"]["padded_tokens"],
                 f"duplicate or non-BF16 activation for {key}")
        frame["arrays"][key] = value.detach().index_select(0, frame["indices"]).flatten(1)

    def _sample(self, original):
        def wrapped(hidden_states, input_batch, grammar_output):
            frame = self.frame
            if frame and frame["extra_logits"]:
                import torch

                rows = torch.tensor(frame["extra_logits"], device=hidden_states.device, dtype=torch.long)
                logits = self.model.compute_logits(hidden_states.index_select(0, rows))
                selected = frame["indices"].detach().cpu().tolist()
                for index, row in enumerate(frame["extra_logits"]):
                    frame["logits"][selected.index(row)] = logits[index].detach().float().clone()
            self.capture_actual_logits = True
            try:
                return original(hidden_states, input_batch, grammar_output)
            finally:
                self.capture_actual_logits = False
        return wrapped

    def _compute_logits(self, original):
        def wrapped(hidden_states):
            logits = original(hidden_states)
            frame = self.frame
            if self.capture_actual_logits and frame and frame["last_logits"]:
                _require(logits is not None and logits.shape == (len(frame["layout"]["rows"]), VOCAB_SIZE),
                         "sampler did not consume complete vocabulary logits on each final TP rank")
                for slot, sample_index in frame["last_logits"]:
                    _require(slot not in frame["logits"], "duplicate logits capture")
                    frame["logits"][slot] = logits[sample_index].detach().float().clone()
            return logits
        return wrapped

    def _sample_tokens(self, original):
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            if self.batch is not None:
                _require(self.frame is not None, "actual scheduler step skipped captured model forward")
                self._commit_step()
            return result
        return wrapped

    def _commit_step(self):
        import numpy as np
        import torch

        frame = self.frame
        starts, seq_lens, token_ids, positions, logits_rows = (t.cpu().tolist() for t in frame["device_inputs"])
        layout = frame["layout"]
        _require(starts == frame["host_starts"] and logits_rows == [end - 1 for end in starts[1:]]
                 and seq_lens == [row["end"] for row in layout["rows"]]
                 and len(token_ids) == len(positions) == layout["padded_tokens"],
                 "actual device InputBatch disagrees with captured query geometry")
        for index, row in enumerate(layout["rows"]):
            _require(positions[starts[index]:starts[index + 1]] == list(range(row["start"], row["end"])),
                     "actual device positions disagree with captured query")
        layout.update(token_ids=token_ids, positions=positions)
        labels = frame["labels"]
        if labels:
            tensors = frame["arrays"]
            _require(set(tensors) == {f"L{layer:02d}_{stage}" for layer in self.layers for stage in STAGES},
                     "sampled step lacks all local activation and attention tensors")
            arrays = {key: value.to("cpu").contiguous().view(torch.uint16).numpy()
                      for key, value in tensors.items()}
            if self.identity["pp_rank"] == PP_SIZE - 1:
                _require(set(frame["logits"]) == set(range(len(labels))), "missing full vocabulary logits")
                arrays["logits"] = torch.stack([frame["logits"][i] for i in range(len(labels))]).cpu().numpy()
            path = self.directory / f"samples-{self.step:07d}.npz"
            pending = path.with_suffix(".tmp")
            raw_bytes = sum(value.nbytes for value in arrays.values())
            _require(self.bytes_written + raw_bytes <= MAX_EVIDENCE_PER_RANK,
                     "bounded raw numeric evidence exhausted")
            with pending.open("xb") as stream:
                np.savez(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            pending.replace(path)
            self.bytes_written += path.stat().st_size
            sample_row = dict(step=self.step, labels=labels, file=path.name, sha256=_sha(path))
            line = json.dumps(sample_row, separators=(",", ":"), allow_nan=False) + "\n"
            self.sample_stream.write(line)
            self.sample_stream.flush()
            os.fsync(self.sample_stream.fileno())
            self.bytes_written += len(line)
            self.completed_positions.update(labels)
        line = json.dumps(frame["layout"], separators=(",", ":"), allow_nan=False) + "\n"
        self.bytes_written += len(line)
        _require(self.bytes_written <= MAX_EVIDENCE_PER_RANK, "bounded InputBatch trace exhausted")
        self.layout_stream.write(line)
        self.layout_stream.flush()
        self.batch = self.frame = None
        self.step += 1

    def close(self):
        for handle in self.handles:
            handle.remove()
        for target, name, had_local, local in reversed(self.patches):
            if had_local:
                setattr(target, name, local)
            else:
                delattr(target, name)
        for stream in (self.layout_stream, self.sample_stream):
            if stream is not None:
                stream.close()

    def finish(self):
        _require(self.batch is None and self.frame is None, "unfinished numeric step")
        expected = ({("checkpoint", *key) for key in self.checkpoints}
                    | {("restore", *key) for key in self.live_anchors})
        _require(self.completed_positions == expected
                 and (self.discover_anchors or self.live_anchors == self.expected_anchors),
                 "missing long output checkpoints or first native restore anchor")
        _require(set(self.internal_ids) == set(self.requests) and self.step > 0,
                 "real InputBatch omitted a declared request")
        self.layout_stream.flush()
        os.fsync(self.layout_stream.fileno())
        document = dict(
            **self.identity, status="completed", layers=list(self.layers), layer_layouts=self.layer_layouts,
            layout="LBHNC", backend="TRITON_ATTN", dtype="bfloat16", steps=self.step,
            pp_sample_queue=self.pp_cadence,
            layout_sha256=_sha(self.layout_path), sample_index_sha256=_sha(self.sample_path),
            restore_anchors=[dict(request_id=req, input_position=pos)
                             for req, pos in sorted(self.live_anchors)],
            internal_ids=self.internal_ids, bytes_written=self.bytes_written,
        )
        _write_json(self.directory / "capture.json", document)
        return dict(**self.identity, steps=self.step, samples=len(self.completed_positions),
                    restore_anchors=document["restore_anchors"],
                    manifest=str(self.directory / "capture.json"))


def install(worker, directory, requests, checkpoints, output_tokens, anchors=None):
    """Attach to actual model execution after loading, before first admission."""
    _require(not hasattr(worker, "_fluxmoe_host_kv_capture"), "capture already installed")
    capture = _Capture(worker, directory, requests, checkpoints, output_tokens, anchors)
    worker._fluxmoe_host_kv_capture = capture
    return dict(capture.identity, pp_sample_queue=capture.pp_cadence)


def finish(worker):
    """Finalize one rank's evidence and remove all diagnostic hooks."""
    capture = worker._fluxmoe_host_kv_capture
    try:
        return capture.finish()
    finally:
        capture.close()
        del worker._fluxmoe_host_kv_capture


def _validate_layout(row, request_table, output_tokens, histories, seen, checkpoint_positions):
    token_ids = row["token_ids"]
    positions = row["positions"]
    _require(0 < row["num_tokens"] <= row["padded_tokens"] == len(token_ids) == len(positions),
             f"invalid actual/padded token extent at step {row['step']}")
    _require(len({req["request_id"] for req in row["rows"]}) == len(row["rows"]) > 0,
             "duplicate or empty InputBatch requests")
    cursor = 0
    for req in row["rows"]:
        request_id = req["request_id"]
        prompt = request_table[request_id]
        start, end, prefill_len = req["start"], req["end"], req["prefill_len"]
        limit = len(prompt) + output_tokens - 1
        _require(0 <= start < end <= limit and len(prompt) <= prefill_len <= limit
                 and req["is_prefilling"] is (start < prefill_len),
                 f"query sequence extent differs for {request_id}")
        count = end - start
        _require(positions[cursor:cursor + count] == list(range(start, end)),
                 "actual absolute token positions differ from query sequence")
        actual_tokens = token_ids[cursor:cursor + count]
        if histories is not None:
            _require(actual_tokens == histories[request_id][start:end],
                     f"consumed token history differs for {request_id} at [{start}, {end})")
        elif start < len(prompt):
            _require(actual_tokens[:len(prompt) - start] == list(prompt[start:min(end, len(prompt))]),
                     f"consumed prompt token IDs differ for {request_id}")
        previous_end = seen.get(request_id, 0)
        _require(start <= previous_end, f"uncaptured position gap for {request_id}")
        seen[request_id] = max(previous_end, end)
        # A checkpoint is the last query row of a step that can emit a token.
        if end >= prefill_len:
            checkpoint_positions.add((request_id, end - 1))
        cursor += count
    _require(cursor == row["num_tokens"], "InputBatch query rows do not consume actual tokens")


def _capture_index(root, rank, request_table, expected_restore):
    directory = root / f"rank{rank}"
    path = directory / "capture.json"
    metadata = _read_json(path)
    layers = list(range(rank // TP_SIZE * LAYERS_PER_STAGE, (rank // TP_SIZE + 1) * LAYERS_PER_STAGE))
    cadence = metadata["pp_sample_queue"]
    depth = (0, 0)
    _require(metadata["status"] == "completed" and metadata["rank"] == rank
             and metadata["tp_rank"] == rank % TP_SIZE and metadata["ep_rank"] == rank % TP_SIZE
             and metadata["pp_rank"] == rank // TP_SIZE and metadata["layers"] == layers
             and set(metadata["layer_layouts"]) == {str(layer) for layer in layers}
             and metadata["layout"] == "LBHNC" and metadata["backend"] == "TRITON_ATTN"
             and metadata["dtype"] == "bfloat16"
             and (cadence["before"], cadence["after"]) == depth
             and 0 <= cadence["invalidated_warmup_slots"] <= depth[0]
             and set(metadata["internal_ids"]) == set(request_table)
             and len(set(metadata["internal_ids"].values())) == len(request_table)
             and all(_external_id(internal, request_table) == external
                     for external, internal in metadata["internal_ids"].items())
             and 0 < metadata["bytes_written"] <= MAX_EVIDENCE_PER_RANK,
             f"incomplete worker, model or storage layout capture for rank {rank}")
    anchors = metadata["restore_anchors"]
    _require(len(anchors) == len(expected_restore)
             and {(a["request_id"], a["input_position"]) for a in anchors} == expected_restore,
             f"rank {rank} capture differs from independently verified swap/read anchors")
    layout = directory / "layout.jsonl"
    _require(_sha(layout) == metadata["layout_sha256"], f"rank {rank} layout evidence changed")
    sample_by_step = {}
    sample_index = directory / "samples.jsonl"
    _require(_sha(sample_index) == metadata["sample_index_sha256"],
             f"rank {rank} sample inventory changed")
    bytes_written = layout.stat().st_size + sample_index.stat().st_size
    for sample in _layout_rows(sample_index):
        step = sample["step"]
        _require(type(step) is int and 0 <= step < metadata["steps"] and step not in sample_by_step,
                 "sample step is outside the recorded InputBatch trace")
        _require(sample["file"] == f"samples-{step:07d}.npz" and sample["labels"],
                 "invalid or empty numeric payload inventory")
        sample_path = directory / sample["file"]
        _require(sample_path.is_file() and not sample_path.is_symlink()
                 and 0 < sample_path.stat().st_size <= MAX_EVIDENCE_PER_RANK,
                 "invalid sample payload file")
        bytes_written += sample_path.stat().st_size
        sample_by_step[step] = (sample_path, sample)
    _require(bytes_written == metadata["bytes_written"], "numeric evidence byte inventory differs")
    return metadata, layout, sample_by_step


def audit_method(root, requests, outputs, checkpoints, output_tokens, anchors, fences):
    """Recompute two-rank capture coverage and check the recorded token history."""
    from itertools import zip_longest
    import numpy as np

    table = _request_table(requests)
    _require(set(outputs) == set(table) and all(len(tokens) == output_tokens for tokens in outputs.values()),
             "complete output histories are required")
    histories = {request: list(prompt) + outputs[request] for request, prompt in table.items()}
    targets, restore = _target_positions(table, checkpoints, output_tokens, anchors)
    expected = {("checkpoint", *item) for item in targets} | {("restore", *item) for item in restore}
    captured = [_capture_index(root, rank, table, restore) for rank in RANKS]
    coverage = set()
    positions = {}
    produced = set()
    step_count = 0
    sizes = []
    for rank, (metadata, _, _) in enumerate(captured):
        receipt = fences[rank]
        _require(all(metadata[k] == receipt[k] for k in ("rank", "pid", "uuid", "tp_rank", "pp_rank", "ep_rank")),
                 "capture owner differs from device completion fence")
        sizes.append(metadata["bytes_written"])
    for step, rows in enumerate(zip_longest(*(_layout_rows(item[1]) for item in captured))):
        row = rows[0]
        _require(row is not None and all(item == row for item in rows) and row["step"] == step,
                 "two-rank actual InputBatch rows differ")
        _validate_layout(row, table, output_tokens, histories, positions, produced)
        sample_rows = [item[2].get(step) for item in captured]
        _require((sample_rows[0] is None) == (sample_rows[1] is None), "two-rank sampling steps differ")
        step_count += 1
        if sample_rows[0] is None:
            continue
        labels = [tuple(label) for label in sample_rows[0][1]["labels"]]
        _require(sample_rows[0][1]["labels"] == sample_rows[1][1]["labels"]
                 and len(set(labels)) == len(labels) and all(label in expected - coverage for label in labels),
                 "wrong, repeated or misaligned numeric checkpoint")
        extent = {r["request_id"]: (r["start"], r["end"]) for r in row["rows"]}
        _require(all(req in extent and extent[req][0] <= pos < extent[req][1]
                     and (kind == "restore" or (req, pos) in produced)
                     for kind, req, pos in labels), "checkpoint row absent from actual InputBatch")
        coverage.update(labels)
        for path, _ in sample_rows:
            with np.load(path, allow_pickle=False) as arrays:
                keys = {f"L{layer:02d}_{stage}" for layer in range(32) for stage in STAGES}
                _require(set(arrays.files) == keys | {"logits"}, "numeric tensor inventory differs")
                logits = arrays["logits"]
                _require(logits.shape == (len(labels), VOCAB_SIZE) and logits.dtype == np.float32
                         and np.isfinite(logits).all(), "invalid captured full-vocabulary logits")
                for key in keys:
                    array = arrays[key]
                    width = HIDDEN_SIZE // 2 if key.endswith("_attention_kernel") else HIDDEN_SIZE
                    _require(array.shape == (len(labels), width) and array.dtype == np.uint16
                             and not ((array & 0x7F80) == 0x7F80).any(), "invalid raw BF16 checkpoint tensor")
    _require(coverage == expected and step_count > 0 and all(item[0]["steps"] == step_count for item in captured)
             and all(positions.get(request) == len(prompt) + output_tokens - 1 for request, prompt in table.items()),
             "long trace or required numeric coverage is incomplete")
    return dict(status="PP1_METHOD_CAPTURE_VERIFIED", rank_steps=step_count, samples_per_rank=len(coverage),
                bytes_by_rank=sizes, logits_tolerance=list(STRICT_TOLERANCE),
                activation_tolerance=list(STRICT_TOLERANCE), attention_tolerance=list(ATTENTION_TOLERANCE))


