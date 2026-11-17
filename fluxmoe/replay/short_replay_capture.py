"""Collect bounded BF16 evidence from the actual PP1 and PP2 forward paths."""

from enum import Enum
from inspect import signature
import json
import os
from pathlib import Path

from fluxmoe.tp2pp1 import pp1_long_capture as method
from fluxmoe.tp2pp1.pp1_long_config import MAX_LEN
from fluxmoe.ref4 import ref4_capture_base as reference
from fluxmoe.replay.short_replay_protocol import (
    BLOCK_SIZE, DETAIL_LAYERS, FLAGS, HEAD_DIM, HIDDEN, KV_HEADS, Q_HEADS,
    REQUEST, REQUESTS, ROLES, SAMPLE_STEPS, SECOND_REQUEST, STEPS, VOCAB, WRITE_LAYER,
    digest, need, read_inputs, registration_rows, target_row, write_capture,
)
from fluxmoe.replay.short_sampler import observe, policy_from


DETAIL = (
    "positions", "q_before_rope", "k_before_rope", "v_before_rope",
    "q_after_rope", "k_after_rope", "v_after_rope", "kernel_q",
    "visible_k", "visible_v", "block_ids", "slot_mapping", "metadata_slot_mapping",
)
WRITE_TENSORS = ("write_input_k", "write_input_v", "write_slot", "written_k", "written_v")
DETAIL_INTEGER = {"positions", "block_ids", "slot_mapping", "metadata_slot_mapping", "write_slot"}
SHARED_DETAIL = ("query_start_loc", "seq_lens")
FOCUS_REQUESTS = (REQUEST, SECOND_REQUEST)
PROJECTION = ("projection_input", "projection_local", "projection_reduced")
LAYER_ONLY = {"residual_after_input_norm", "residual_after_attention", "layer_residual"}
FULL_ROW = {*method.STAGES, *PROJECTION, *LAYER_ONLY}


def detail_key(request_id, name):
    return f"r{request_id.rsplit('-', 1)[-1]}_{name}"


def layer_extra_keys(step, layer):
    keys = set(PROJECTION)
    if layer in DETAIL_LAYERS:
        keys.update(SHARED_DETAIL)
        keys.update(detail_key(rid, name) for rid in FOCUS_REQUESTS for name in DETAIL)
    if write_capture(step, layer):
        keys.update(detail_key(REQUEST, name) for name in WRITE_TENSORS)
    return keys


def rank_byte_limit(role):
    return method.MAX_EVIDENCE_PER_RANK if role == "B" else reference.MAX_EVIDENCE_PER_RANK


def record_once(records, name, value):
    need(name not in records, f"duplicate diagnostic boundary: {name}")
    records[name] = value


def describe(value):
    import torch

    if isinstance(value, torch.Tensor):
        return dict(shape=list(value.shape), stride=list(value.stride()),
                    storage_offset=value.storage_offset(), dtype=str(value.dtype))
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, (type(None), bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        return [describe(item) for item in value]
    raise ValueError(f"unsupported Triton launch argument type: {type(value).__name__}")


class LaunchRecorder:
    """Observe the exact JIT launch selected by the installed Triton Python caller."""

    def __init__(self, kernel, name, capture):
        self.kernel = kernel
        self.name = name
        self.capture = capture

    def __getattr__(self, name):
        return getattr(self.kernel, name)

    def __getitem__(self, grid):
        launch = self.kernel[grid]
        scope = self.capture.active_attention
        if scope is None or not scope["in_unified"]:
            return launch

        def wrapped(*args, **kwargs):
            need(not args and isinstance(grid, tuple) and all(type(n) is int and n > 0 for n in grid),
                 "diagnostic Triton launch ABI differs")
            if self.name == "attention":
                call = scope["unified"]
                need(all(kwargs[key] is call[arg] for key, arg in (
                    ("key_cache_ptr", "k"), ("value_cache_ptr", "v"), ("query_ptr", "q"),
                    ("block_tables_ptr", "block_table"), ("seq_lens_ptr", "seqused_k"),
                    ("query_start_len_ptr", "cu_seqlens_q"), ("output_ptr", "out"),
                )), "actual Triton launch changed the bound query or KV operands")
            result = launch(*args, **kwargs)
            meta = getattr(result, "metadata", None)
            record_once(scope["launches"], self.name, dict(
                grid=list(grid), arguments={name: describe(value) for name, value in kwargs.items()},
                compiled={name: getattr(meta, name) for name in ("num_warps", "num_stages")
                          if type(getattr(meta, name, None)) is int},
            ))
            return result

        return wrapped


def capture_visible(tensors, row, token, length, call, slots, metadata_slots):
    """Gather the visible logical prefix from the exact operands of this launch."""
    import torch

    q, k, v = (call[key] for key in ("q", "k", "v"))
    table = call["block_table"]
    pages = (length + BLOCK_SIZE - 1) // BLOCK_SIZE
    need(tuple(q.shape[1:]) == (Q_HEADS, HEAD_DIM)
         and k.shape == v.shape and tuple(k.shape[1:]) == (BLOCK_SIZE, KV_HEADS, HEAD_DIM)
         and q.dtype == k.dtype == v.dtype == torch.bfloat16
         and table.ndim == 2 and pages <= table.shape[1] <= 512
         and table.shape[0] == q.shape[0] == REQUESTS,
         "native Triton query or paged KV shape differs")
    blocks = table[row, :pages].detach().clone()
    # Keep the actual IDs for host-side proof. Guard the diagnostic gather itself
    # from invalid indices without treating clamped IDs as valid evidence.
    safe = blocks.to(torch.long).clamp(0, k.shape[0] - 1)
    captured = {
        "kernel_q": q[token].detach().clone(),
        "block_ids": blocks,
        "slot_mapping": slots[token:token+1].detach().clone(),
        "metadata_slot_mapping": metadata_slots[token:token+1].detach().clone(),
        "visible_k": k.detach().index_select(0, safe).flatten(0, 1)[:length].clone(),
        "visible_v": v.detach().index_select(0, safe).flatten(0, 1)[:length].clone(),
    }
    for name, value in captured.items():
        record_once(tensors, name, value)


def cache_views(cache):
    return tuple(cache.transpose(1, 2).split(HEAD_DIM, dim=-1))


def same_view(left, right):
    return (left.data_ptr() == right.data_ptr() and left.device == right.device and left.dtype == right.dtype
            and left.shape == right.shape and left.stride() == right.stride())


class ShortCapture:
    def __init__(self, worker, directory, inputs, id_map, role):
        import torch

        self.plan, requests, _histories = read_inputs(Path(inputs))
        self.role = role
        self.id_map = id_map
        self.active_attention = None
        self.detail = {}
        self.queued = {}
        self.queued_bytes = 0
        self.full_logits = None
        self.processed_logits = None
        self.sampled_ids = None
        self.logits_input = None
        self.fenced = False
        self.rope_owners = {}
        self.prompts = {r["request_id"]: r["prompt_token_ids"] for r in requests}
        self.sampler_policy = policy_from(inputs)
        self.sampler_registrations = {}
        need(set(id_map.values()) == {r["request_id"] for r in requests}
             and len(id_map) == len(requests), "request owner mapping differs")
        worker_requests = [dict(request_id=internal, prompt_token_ids=self.prompts[canonical])
                           for internal, canonical in id_map.items()]
        # anchors=None：恢复锚点由实际运行发现（每个请求只登记首次恢复读取）
        super().__init__(worker, directory, worker_requests, (4096,), 4096, None)
        try:
            canonical_to_internal = {canonical: internal for internal, canonical in id_map.items()}
            self.checkpoints = {(canonical_to_internal[row["request_id"]], row["end"] - 1)
                                for step in SAMPLE_STEPS for row in self.plan[step]["rows"]}
            self._install_launch_hooks()
            if self.runner.is_last_pp_rank:
                self._patch(self.runner.sampler, "sample", self._native_sample)
                self.handles.append(self.model.model.norm.register_forward_hook(self._capture_final_norm))
            blocks = ROLES[role][3]
            need(self.runner.kv_cache_config.num_blocks == blocks
                 and all(layout["shape"][0] == blocks for layout in self.layer_layouts.values()),
                 "actual KV block budget differs")
            if role == "reference":
                need(self.runner.vllm_config.kv_transfer_config is None, "reference KV must be resident")
                with torch.inference_mode():
                    for index in self.layers:
                        self.model.model.layers[index].self_attn.attn.kv_cache.zero_()
                torch.cuda.synchronize(worker.device)
        except BaseException:
            self.close()
            raise

    def _begin_forward(self, module, args):
        super()._begin_forward(module, args)
        # 恢复读取的逐位证据由连接器写入 kv 目录，回收后单独复算；这里不在恢复处采集张量
        if self.frame is not None and any(key[0] == "restore" for key in self.frame["labels"]):
            need(self.step not in SAMPLE_STEPS and all(key[0] == "restore" for key in self.frame["labels"]),
                 "host-KV restore read inside the sampled window")
            self.frame.update(indices=None, labels=[], last_logits=[], extra_logits=[])

    def _prepare_inputs(self, original):
        prepare = super()._prepare_inputs(original)

        def wrapped(scheduler_output, batch_req_state, batch_desc):
            import torch

            need(self.step < STEPS, "native scheduler submitted work beyond the sealed prefix")
            expected = self.plan[self.step]
            planned = expected["rows"]
            ids = [self.id_map[key] for key in batch_req_state.req_ids]
            need(ids == [row["request_id"] for row in planned]
                 and batch_req_state.num_scheduled_tokens.tolist()
                 == [row["end"] - row["start"] for row in planned],
                 f"native scheduler differs from the frozen batch at step {self.step}")
            if self.role == "reference":
                req_states = self.runner.req_states
                for req_idx, row in zip(batch_req_state.idx_mapping_np, planned, strict=True):
                    index = int(req_idx)
                    need(int(req_states.num_computed_tokens_np[index]) == row["start"],
                         "reference scheduler CPU position differs")
                    req_states.num_computed_tokens.stage_write_elem(index, row["start"])
                req_states.num_computed_tokens.apply_write()
            batch = prepare(scheduler_output, batch_req_state, batch_desc)
            need(batch.num_tokens == expected["num_tokens"]
                 and batch.num_tokens_after_padding == expected["padded_tokens"],
                 "native token extent differs")
            # 两臂都喂冻结的 H/B 输入；B 的选词可能在 step 395 与原历史不同，不能让它改变 step 396 的输入
            batch.input_ids.copy_(torch.tensor(expected["token_ids"], dtype=batch.input_ids.dtype,
                                               device=batch.input_ids.device))
            observe(self, scheduler_output.scheduled_new_reqs)
            return batch
        return wrapped

    def restore_positions(self):
        return {}

    def _attach_layer_hooks(self, index, layer, attention):
        super()._attach_layer_hooks(index, layer, attention)
        owner = layer.self_attn
        projection = owner.o_proj
        need(type(owner).__name__ == "MixtralAttention"
             and (owner.q_size, owner.kv_size, owner.head_dim) == (2048, 512, HEAD_DIM)
             and type(projection).__name__ == "RowParallelLinear" and projection.reduce_results
             and projection.input_is_parallel and projection.tp_size == 2 and projection.bias is None,
             f"unexpected Mixtral attention or row-parallel projection for layer {index}")
        self.rope_owners.setdefault(id(owner.rotary_emb), []).append(index)
        self._patch(owner, "forward", lambda original: self._attention_forward(original, index, owner))
        self._patch(projection, "forward", lambda original: self._projection_forward(original, index))

        if index in DETAIL_LAYERS:
            def before_rope(_module, _args, output):
                scope = self.active_attention
                if scope is not None and scope["layer"] == index:
                    qkv, _bias = output
                    self._record_qkv(scope, "before", qkv.split((2048, 512, 512), dim=-1))

            def after_rope(_module, args):
                scope = self.active_attention
                if scope is not None and scope["layer"] == index:
                    self._record_qkv(scope, "after", args)

            self.handles.append(owner.qkv_proj.register_forward_hook(before_rope))
            self.handles.append(attention.register_forward_pre_hook(after_rope))
        if index == WRITE_LAYER:
            self._patch(attention.impl, "do_kv_cache_update", self._kv_update)

        def residual_after_input_norm(_module, args, output):
            if self.frame is None or self.step not in SAMPLE_STEPS:
                return
            # The first norm can return only a tensor when no residual exists.
            residual = output[1] if isinstance(output, tuple) else args[0]
            self._capture_value(index, "residual_after_input_norm", residual)

        def residual_after_attention(_module, _args, output):
            if self.frame is not None and self.step in SAMPLE_STEPS:
                need(isinstance(output, tuple) and len(output) == 2, "missing post-attention residual")
                self._capture_value(index, "residual_after_attention", output[1])

        def layer_residual(_module, _args, output):
            if self.frame is not None and self.step in SAMPLE_STEPS:
                need(isinstance(output, tuple) and len(output) == 2, "missing decoder residual")
                self._capture_value(index, "layer_residual", output[1])

        self.handles.append(layer.input_layernorm.register_forward_hook(residual_after_input_norm))
        self.handles.append(layer.post_attention_layernorm.register_forward_hook(residual_after_attention))
        self.handles.append(layer.register_forward_hook(layer_residual))
        if index > 0:
            def layer_residual_input(_module, args, kwargs):
                value = kwargs["residual"] if "residual" in kwargs else args[2]
                self._capture_value(index, "layer_residual_input", value)

            self.handles.append(layer.register_forward_pre_hook(layer_residual_input, with_kwargs=True))

    def _capture_final_norm(self, _module, _args, output):
        import torch

        if self.frame is None or self.step not in SAMPLE_STEPS:
            return
        value = output[0] if isinstance(output, tuple) else output
        need(value.shape == (REQUESTS, HIDDEN) and value.dtype == torch.bfloat16,
             "unexpected final RMSNorm shape or dtype")
        record_once(self.frame["arrays"], "final_norm", value.detach().clone())

    def _attention_forward(self, original, index, owner):
        def wrapped(positions, hidden_states):
            frame = self.frame
            if frame is None or self.step not in SAMPLE_STEPS:
                return original(positions, hidden_states)
            need(self.active_attention is None and index not in self.detail,
                 f"nested or duplicate MixtralAttention.forward for layer {index}")
            targets, tensors = {}, {}
            if index in DETAIL_LAYERS:
                for request_id in FOCUS_REQUESTS:
                    batch_row, request = target_row(self.plan[self.step], request_id)
                    token = frame["host_starts"][batch_row]
                    targets[request_id] = dict(row=batch_row, token_index=token, visible_tokens=request["end"])
                    tensors[detail_key(request_id, "positions")] = positions[token:token+1].detach().clone()
            scope = dict(layer=index, owner=owner, targets=targets, tensors=tensors,
                         in_projection=False, in_unified=False, unified=None, launches={}, metadata=None,
                         writer=None, write_views=None)
            self.active_attention = scope
            try:
                result = original(positions, hidden_states)
                need(set(scope["tensors"]) == layer_extra_keys(self.step, index)
                     and (scope["metadata"] is not None) == bool(targets),
                     f"layer {index} omitted a diagnostic forward boundary")
                record_once(self.detail, index, (scope["tensors"], scope["metadata"]))
                return result
            finally:
                self.active_attention = None
        return wrapped

    def _record_qkv(self, scope, side, qkv):
        import torch

        need(len(qkv) == 3, "actual QKV call ABI differs")
        for name, value, heads in zip(("q", "k", "v"), qkv, (Q_HEADS, KV_HEADS, KV_HEADS), strict=True):
            need(value.shape == (self.frame["layout"]["padded_tokens"], heads * HEAD_DIM)
                 and value.dtype == torch.bfloat16, "actual RoPE operand shape or dtype differs")
            for request_id, site in scope["targets"].items():
                record_once(scope["tensors"], detail_key(request_id, f"{name}_{side}_rope"),
                            value[site["token_index"]].detach().reshape(heads, HEAD_DIM).clone())

    def _kv_update(self, original):
        from vllm.model_executor.layers.attention.attention import get_attention_context

        def wrapped(layer, key, value, kv_cache, slot_mapping):
            import torch

            scope = self.active_attention
            if scope is None or not write_capture(self.step, scope["layer"]):
                return original(layer, key, value, kv_cache, slot_mapping)
            need(scope["writer"] is None and layer is scope["owner"].attn, "duplicate or wrong KV writer")
            _, owner, cache, slots = get_attention_context(layer.layer_name)
            need(owner is layer and kv_cache is cache is layer.kv_cache and slots is slot_mapping
                 and slot_mapping.shape == (REQUESTS,) and slot_mapping.dtype in (torch.int32, torch.int64)
                 and kv_cache.dtype == torch.bfloat16
                 and key.shape == value.shape == (REQUESTS, KV_HEADS, HEAD_DIM)
                 and key.dtype == value.dtype == torch.bfloat16,
                 "actual KV writer operands differ from the active Triton attention layer")
            token = scope["targets"][REQUEST]["token_index"]
            slot = slot_mapping[token:token+1].detach().clone()
            values = scope["tensors"]
            for letter, source in (("k", key), ("v", value)):
                record_once(values, detail_key(REQUEST, f"write_input_{letter}"), source[token].detach().clone())
            result = original(layer, key, value, kv_cache, slot_mapping)
            views = cache_views(kv_cache)
            # Clamp the diagnostic gather only. The audit validates the original, unclamped slot.
            safe = slot.to(torch.long).clamp(0, views[0].shape[0] * BLOCK_SIZE - 1)
            page, offset = safe // BLOCK_SIZE, safe % BLOCK_SIZE
            for letter, dest in zip(("k", "v"), views, strict=True):
                record_once(values, detail_key(REQUEST, f"written_{letter}"), dest[page, offset][0].detach())
            record_once(values, detail_key(REQUEST, "write_slot"), slot)
            scope["writer"] = dict(layer_name=layer.layer_name, backend=type(layer.impl).__name__,
                                   token_index=token, key=describe(key), value=describe(value),
                                   slot_mapping=describe(slot_mapping),
                                   cache_k=describe(views[0]), cache_v=describe(views[1]))
            scope["write_views"] = views
            return result
        return wrapped

    def _projection_forward(self, original, index):
        def wrapped(input_):
            scope = self.active_attention
            if scope is None or scope["layer"] != index:
                return original(input_)
            need(not scope["in_projection"], "nested O projection")
            record_once(scope["tensors"], "projection_input", input_.detach().clone())
            scope["in_projection"] = True
            try:
                return original(input_)
            finally:
                scope["in_projection"] = False
        return wrapped

    def _all_reduce(self, original):
        def wrapped(input_):
            import torch

            scope = self.active_attention
            if scope is None or not scope["in_projection"]:
                return original(input_)
            need(input_.shape == (REQUESTS, HIDDEN) and input_.dtype == torch.bfloat16,
                 "actual O projection local shape or dtype differs")
            record_once(scope["tensors"], "projection_local", input_.detach().clone())
            reduced = original(input_)
            need(reduced.shape == input_.shape and reduced.dtype == input_.dtype,
                 "actual O projection reduction shape or dtype differs")
            record_once(scope["tensors"], "projection_reduced", reduced.detach().clone())
            return reduced
        return wrapped

    def _unified_attention(self, original):
        from vllm.model_executor.layers.attention.attention import get_attention_context

        bind = signature(original)

        def wrapped(*args, **kwargs):
            scope = self.active_attention
            if scope is None or not scope["targets"]:
                return original(*args, **kwargs)
            need(scope["unified"] is None and not scope["in_unified"],
                 "nested or duplicate native Triton attention")
            bound = bind.bind(*args, **kwargs)
            bound.apply_defaults()
            call = bound.arguments
            attention = scope["owner"].attn
            meta, owner, cache, slots = get_attention_context(attention.layer_name)
            need(owner is attention and cache is attention.kv_cache
                 and type(meta).__name__ == "TritonAttentionMetadata" and not meta.use_cascade
                 and call["cu_seqlens_q"] is meta.query_start_loc and call["seqused_k"] is meta.seq_lens
                 and call["block_table"] is meta.block_table and slots is not None
                 and call["causal"] is True and tuple(call["window_size"]) == (-1, -1)
                 and call["max_seqlen_q"] == 1
                 and max(row["end"] for row in self.plan[self.step]["rows"]) <= call["max_seqlen_k"] <= MAX_LEN
                 and call["kv_quant_mode"].name == "NONE" and call["softcap"] == 0
                 and all(call[key] is None for key in (
                     "alibi_slopes", "qq_bias", "sinks", "mm_prefix_range",
                     "rswa_prefix_lens", "rswa_window", "output_scale",
                 )), "actual Triton call is outside the bound full causal BF16 scope")
            need(all(same_view(call[letter], view) for letter, view in zip(("k", "v"), cache_views(cache), strict=True)),
                 "Triton read operands do not bind the active layer cache")
            if write_capture(self.step, scope["layer"]):
                need(scope["writer"] is not None and all(
                    same_view(call[letter], view) for letter, view in zip(("k", "v"), scope["write_views"], strict=True)
                ), "the sampled KV write did not feed this Triton cache")
            scope["unified"] = call
            scope["in_unified"] = True
            try:
                result = original(*args, **kwargs)
            finally:
                scope["in_unified"] = False
            launches = scope["launches"]
            need("attention" in launches, "actual Triton JIT launch was not observed")
            use_3d = launches["attention"]["arguments"]["IS_3D"]
            need(type(use_3d) is bool and set(launches) == ({"attention", "reduce"} if use_3d else {"attention"}),
                 "actual Triton softmax reduction launch coverage differs")
            for request_id, site in scope["targets"].items():
                tensors = {}
                capture_visible(tensors, site["row"], site["token_index"], site["visible_tokens"],
                                call, slots, meta.slot_mapping)
                for name, value in tensors.items():
                    record_once(scope["tensors"], detail_key(request_id, name), value)
            for name, arg in (("query_start_loc", "cu_seqlens_q"), ("seq_lens", "seqused_k")):
                record_once(scope["tensors"], name, call[arg].detach().clone())
            scope["metadata"] = dict(
                layer_name=attention.layer_name, targets=scope["targets"], launch=launches,
                unified={key: describe(value) for key, value in call.items()},
            )
            if scope["writer"] is not None:
                scope["metadata"]["writer"] = scope["writer"]
            return result
        return wrapped

    def _install_launch_hooks(self):
        from vllm.model_executor.layers import linear
        from vllm.v1.attention.backends import triton_attn
        from vllm.v1.attention.ops import triton_unified_attention as ops

        need(triton_attn.unified_attention is ops.unified_attention, "Triton module binding differs")
        self._patch(triton_attn, "unified_attention", self._unified_attention)
        self._patch(ops, "kernel_unified_attention", lambda kernel: LaunchRecorder(kernel, "attention", self))
        self._patch(ops, "reduce_segments", lambda kernel: LaunchRecorder(kernel, "reduce", self))
        self._patch(linear, "tensor_model_parallel_all_reduce", self._all_reduce)

    def _compute_logits(self, original):
        def wrapped(hidden_states):
            active = self.capture_actual_logits and self.frame is not None and self.step in SAMPLE_STEPS
            if active:
                import torch

                need(self.logits_input is None and hidden_states.shape == (REQUESTS, HIDDEN)
                     and hidden_states.dtype == torch.bfloat16,
                     "unexpected native logits input at final RMSNorm boundary")
                self.logits_input = hidden_states.detach().clone()
            logits = original(hidden_states)
            if active:
                need(self.full_logits is None and logits is not None and logits.shape == (REQUESTS, VOCAB),
                     "missing or duplicate full-vocabulary native sampler logits")
                self.full_logits = logits.detach().float().clone(), str(logits.dtype)
            return logits
        return wrapped

    def _native_sample(self, original):
        def wrapped(logits, *args, **kwargs):
            import torch

            result = original(logits, *args, **kwargs)
            if self.capture_actual_logits and self.frame is not None and self.step in SAMPLE_STEPS:
                sampled, processed = result
                need(self.processed_logits is None and self.sampled_ids is None
                     and self.full_logits is not None and processed.shape == (REQUESTS, VOCAB)
                     and processed.dtype == torch.float32 and sampled.numel() == REQUESTS
                     and sampled.dtype in (torch.int32, torch.int64),
                     "native post-mask logits or greedy token boundary differs")
                self.processed_logits = processed.detach().clone()
                self.sampled_ids = sampled.detach().reshape(REQUESTS).clone()
            return result
        return wrapped

    def _commit_step(self):
        frame = self.frame
        starts, lengths, tokens, positions, logits_rows = (t.cpu().tolist() for t in frame["device_inputs"])
        actual = frame["layout"]
        for row in actual["rows"]:
            row["request_id"] = self.id_map[row["request_id"]]
        need(starts == frame["host_starts"] and logits_rows == [end - 1 for end in starts[1:]]
             and lengths == [row["end"] for row in actual["rows"]],
             "actual InputBatch device geometry differs")
        actual.update(token_ids=tokens, positions=positions)
        need(actual == self.plan[self.step], f"actual InputBatch differs at step {self.step}")
        if self.step in SAMPLE_STEPS:
            canonical_to_internal = {canonical: internal for internal, canonical in self.id_map.items()}
            expected = [("checkpoint", canonical_to_internal[row["request_id"]], row["end"] - 1)
                        for row in actual["rows"]]
            has_logits = self.identity["pp_rank"] == (0 if self.role == "B" else 1)
            expected_arrays = {f"L{i:02d}_{stage}" for i in self.layers for stage in (*method.STAGES, *LAYER_ONLY)}
            expected_arrays.update(f"L{i:02d}_layer_residual_input" for i in self.layers if i > 0)
            if has_logits:
                expected_arrays.add("final_norm")
            need(frame["labels"] == expected and self.step not in self.queued
                 and not self.live_anchors and self.active_attention is None
                 and set(self.detail) == set(self.layers)
                 and set(frame["arrays"]) == expected_arrays,
                 "step lacks bound layer, logits or attention evidence")
            payload = frame["arrays"]
            details = {}
            for index, (tensors, metadata) in self.detail.items():
                if metadata is not None:
                    details[str(index)] = metadata
                payload.update((f"L{index:02d}_{key}", value) for key, value in tensors.items())
            need(all(has_logits == (value is not None) for value in
                     (self.full_logits, self.processed_logits, self.sampled_ids, self.logits_input)),
                 "native sampler capture stage differs")
            source_dtype = None
            if self.full_logits is not None:
                payload["logits"], source_dtype = self.full_logits
                payload["processed_logits"] = self.processed_logits
                payload["sampled_ids"] = self.sampled_ids
                payload["logits_input"] = self.logits_input
            self.queued_bytes += sum(t.numel() * t.element_size() for t in payload.values())
            need(self.queued_bytes <= rank_byte_limit(self.role), "bounded diagnostic device capture exceeded")
            self.queued[self.step] = payload, dict(step=self.step, layers=details, logits_source_dtype=source_dtype)
        else:
            need(not frame["labels"] and not self.detail
                 and self.full_logits is self.processed_logits is self.sampled_ids is self.logits_input is None,
                 "diagnostic tensor escaped its three-step scope")
        self.layout_stream.write(json.dumps(actual, separators=(",", ":"), allow_nan=False) + "\n")
        self.layout_stream.flush()
        self.detail = {}
        self.full_logits = self.processed_logits = self.sampled_ids = self.logits_input = None
        self.batch = self.frame = None
        self.step += 1

    def finish(self):
        import numpy as np
        import torch

        need(self.fenced and self.step == STEPS and tuple(self.queued) == SAMPLE_STEPS
             and self.active_attention is None and self.batch is None and self.frame is None
             and set(self.internal_ids) == set(self.id_map),
             "short evidence requires original-rank completion and all frozen InputBatches")
        want = len(registration_rows(self.plan)) if self.identity["pp_rank"] == (0 if self.role == "B" else 1) else 0
        need(len(self.sampler_registrations) == want, "native sampler registration coverage differs")
        os.fsync(self.layout_stream.fileno())
        for step, (payload, metadata) in self.queued.items():
            arrays = {}
            for key, value in payload.items():
                cpu = value.to("cpu").contiguous()
                if value.dtype == torch.bfloat16:
                    cpu = cpu.view(torch.uint16)
                arrays[key] = cpu.numpy()
            path = self.directory / f"sample-{step}.npz"
            with path.with_suffix(".tmp").open("xb") as stream:
                np.savez(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            path.with_suffix(".tmp").replace(path)
            meta_path = self.directory / f"sample-{step}.json"
            method._write_json(meta_path, metadata)
            self.sample_stream.write(json.dumps(dict(
                step=step, file=path.name, sha256=digest(path),
                metadata=meta_path.name, metadata_sha256=digest(meta_path),
            )) + "\n")
        self.sample_stream.flush()
        os.fsync(self.sample_stream.fileno())
        size = sum(path.stat().st_size for path in self.directory.iterdir())
        need(size <= rank_byte_limit(self.role), "bounded raw rank evidence exceeded")
        receipt = dict(
            self.identity, role=self.role, steps=self.step, layers=list(self.layers), dtype="bfloat16",
            backend="TRITON_ATTN", layout="LBHNC", layer_layouts=self.layer_layouts,
            layout_sha256=digest(self.layout_path), sample_index_sha256=digest(self.sample_path),
            sample_steps=list(SAMPLE_STEPS), raw_tensor_bytes=self.queued_bytes, bytes_written=size,
            request_ids=self.id_map, rope_shared_layers=list(self.rope_owners.values()),
            pp_sample_queue=self.pp_cadence, fence_before_readback=True, **FLAGS,
        )
        method._write_json(self.directory / "capture.json", receipt)
        self.queued.clear()
        return dict(self.identity, steps=self.step, samples=len(SAMPLE_STEPS), role=self.role,
                    sampler_registrations=list(self.sampler_registrations.values()),
                    manifest=str(self.directory / "capture.json"))


class BShortCapture(ShortCapture, method._Capture):
    pass


class ResidentShortCapture(ShortCapture, reference._Capture):
    pass


def install_b(worker, directory, inputs, id_map):
    need(not hasattr(worker, "_fluxmoe_host_kv_capture"), "B capture already installed")
    capture = BShortCapture(worker, directory, inputs, id_map, "B")
    worker._fluxmoe_host_kv_capture = capture
    return dict(capture.identity, rope_shared_layers=list(capture.rope_owners.values()))


def install_reference(worker, directory, inputs, id_map):
    need(not hasattr(worker, "_ref4_capture"), "resident capture already installed")
    capture = ResidentShortCapture(worker, directory, inputs, id_map, "reference")
    worker._ref4_capture = capture
    return dict(capture.identity, pp_sample_queue=capture.pp_cadence, model_resident_bf16=True,
                resident_kv_blocks=ROLES["reference"][3], rope_shared_layers=list(capture.rope_owners.values()))


def fence_b(worker):
    receipt = method.fence(worker)
    worker._fluxmoe_host_kv_capture.fenced = True
    return receipt


def fence_reference(worker):
    receipt = reference.fence(worker)
    worker._ref4_capture.fenced = True
    return receipt
