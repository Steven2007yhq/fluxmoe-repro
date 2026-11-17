"""Recompute the diagnostic scope from two recovered, fenced short attempts."""

import argparse
from hashlib import sha256
from itertools import accumulate
import os
from pathlib import Path
import resource
import sys

import numpy as np

from fluxmoe.tp2pp1 import pp1_long_capture as b_capture
from fluxmoe.tp2pp1.pp1_long_config import MAX_LEN
from fluxmoe.ref4 import ref4_capture_base as resident_capture
from fluxmoe.tp2pp1.pp1_long_driver import write_json
from fluxmoe.ref4.ref4_sampling import expected_registration
from fluxmoe.replay.short_replay_capture import DETAIL_INTEGER, FOCUS_REQUESTS, FULL_ROW, detail_key, layer_extra_keys, rank_byte_limit
from fluxmoe.replay.short_sampler import policy_from, verify_checkpoint
from fluxmoe.replay.short_replay_protocol import (
    DELIVERY_ROOT,
    BLOCK_SIZE, DETAIL_LAYERS, FLAGS, HEAD_DIM, HIDDEN, INPUT_HASHES, INPUT_TOKENS, KV_HEADS, LAYOUT, PLAN,
    PREDICTIONS, Q_HEADS, READ_STEP, REFERENCE_PREDICTIONS, REQUEST, REQUESTS, ROLES, SAMPLE_STEPS,
    SECOND_REQUEST, STEPS, TOLERANCES, VOCAB, WRITE_LAYER, WRITE_POSITION, WRITE_STEP,
    digest, load, need, origin, own_work, read_inputs, registration_rows, rows, runtime, target_row, write_capture,
)


KV = ("visible_k", "visible_v", "current_k", "current_v")
TENSOR_ORDER = (
    "layer_input", "layer_residual_input", "input_norm", "residual_after_input_norm",
    "q_before_rope", "k_before_rope", "v_before_rope", "q_after_rope", "k_after_rope", "v_after_rope",
    "kernel_q", "write_input_k", "write_input_v", "written_k", "written_v", *KV,
    "attention_kernel", "projection_input", "projection_local", "projection_reduced",
    "attention_output", "post_attention_norm", "residual_after_attention", "moe_output",
    "layer_output", "layer_residual",
)


def finite_bf16(values):
    return bool(np.all((values & np.uint16(0x7F80)) != np.uint16(0x7F80)))


def local_layers(role, rank):
    span = ROLES[role][2]
    first = rank // 2 * span
    return range(first, first + span)


def load_sample(folder, row):
    step = row["step"]
    data, metadata = folder / f"sample-{step}.npz", folder / f"sample-{step}.json"
    need(row["file"] == data.name and row["metadata"] == metadata.name
         and digest(data) == row["sha256"] and digest(metadata) == row["metadata_sha256"],
         f"sample hash or path differs in {folder.name}, step {step}")
    return np.load(data, allow_pickle=False), load(metadata)


def check_launch(metadata, layer, max_length, blocks):
    call, launches = metadata["unified"], metadata["launch"]
    need(metadata["layer_name"].endswith(f".layers.{layer}.self_attn.attn")
         and call["causal"] is True and call["window_size"] == [-1, -1]
         and call["max_seqlen_q"] == 1 and max_length <= call["max_seqlen_k"] <= MAX_LEN
         and call["kv_quant_mode"] == "NONE" and call["softmax_scale"] == HEAD_DIM ** -0.5
         and call["softcap"] == 0
         and all(call[key] is None for key in ("sinks", "alibi_slopes", "qq_bias", "mm_prefix_range",
                                               "rswa_prefix_lens", "rswa_window", "output_scale")),
         "actual attention call or supported mask differs")
    args = launches["attention"]["arguments"]
    grid = launches["attention"]["grid"]
    use_3d = args["IS_3D"]
    need(call["q"]["shape"] == [REQUESTS, Q_HEADS, HEAD_DIM]
         and call["out"]["shape"] == [REQUESTS, Q_HEADS, HEAD_DIM]
         and call["k"]["shape"] == call["v"]["shape"] == [blocks, BLOCK_SIZE, KV_HEADS, HEAD_DIM]
         and all(call[key]["dtype"] == "torch.bfloat16" for key in ("q", "k", "v", "out"))
         and call["cu_seqlens_q"]["shape"] == [REQUESTS + 1] and call["seqused_k"]["shape"] == [REQUESTS]
         and call["block_table"]["shape"][0] == REQUESTS
         and args["BLOCK_SIZE"] == BLOCK_SIZE and args["HEAD_SIZE"] == HEAD_DIM
         and args["num_seqs"] == REQUESTS and args["num_query_heads"] == Q_HEADS
         and args["num_queries_per_kv"] == Q_HEADS // KV_HEADS
         and args["scale"] == call["softmax_scale"] and args["softcap"] == 0
         and args["USE_CAUSAL"] is True and args["SLIDING_WINDOW"] == 0
         and all(args[key] is False for key in (
             "USE_PER_SEQ_CAUSAL", "USE_ALIBI_SLOPES", "USE_QQ_BIAS", "USE_SOFTCAP",
             "USE_SINKS", "USE_MM_PREFIX", "USE_R_SWA", "USE_FP8", "Q_IS_FP8",
         ))
         and args["block_table_stride"] == call["block_table"]["stride"][0]
         and all(args[f"stride_{kind}_cache_{axis}"] == call[kind]["stride"][axis]
                 for kind in ("k", "v") for axis in range(4))
         and all(args[key] == call[bound] for key, bound in (
             ("query_ptr", "q"), ("key_cache_ptr", "k"), ("value_cache_ptr", "v"),
             ("output_ptr", "out"), ("block_tables_ptr", "block_table"),
             ("seq_lens_ptr", "seqused_k"), ("query_start_len_ptr", "cu_seqlens_q"),
         )), "Triton JIT operands or exact launch parameters differ")
    need(type(use_3d) is bool and args["BLOCK_Q"] > 0
         and grid[:2] == [REQUESTS // args["BLOCK_Q"] + REQUESTS, KV_HEADS]
         and args["TILE_SIZE"] > 0,
         "Triton attention launch grid differs")
    if use_3d:
        reduction = launches.get("reduce")
        need(set(launches) == {"attention", "reduce"} and reduction is not None
             and grid[2:] == [args["NUM_SEGMENTS_PER_SEQ"]]
             and reduction["grid"] == [REQUESTS, Q_HEADS]
             and reduction["arguments"]["NUM_SEGMENTS_PER_SEQ"] == args["NUM_SEGMENTS_PER_SEQ"]
             and reduction["arguments"]["seq_lens_ptr"] == call["seqused_k"]
             and reduction["arguments"]["query_start_len_ptr"] == call["cu_seqlens_q"],
             "missing or misbound Triton segmented softmax reduction")
    else:
        need(set(launches) == {"attention"} and len(grid) == 2, "unexpected Triton reduction on the 2D path")


def validate_sample(arrays, metadata, layout, role, rank, outputs, policy):
    layer_indices = local_layers(role, rank)
    blocks = ROLES[role][3]
    has_logits = role == "B" or rank >= 2
    step = layout["step"]
    starts = [0, *accumulate(r["end"] - r["start"] for r in layout["rows"])]
    lengths = [row["end"] for row in layout["rows"]]
    expected = {f"L{i:02d}_{key}" for i in layer_indices for key in FULL_ROW | layer_extra_keys(step, i)}
    expected.update(f"L{i:02d}_layer_residual_input" for i in layer_indices if i > 0)
    if has_logits:
        expected.update(("logits", "processed_logits", "sampled_ids", "final_norm", "logits_input"))
    need(set(arrays.files) == expected and set(metadata["layers"]) == {str(i) for i in layer_indices if i in DETAIL_LAYERS}
         and metadata["step"] == step,
         "sample tensors, metadata or canonical request differs")
    sampler_bytes = 0
    logits_input_different = 0
    if has_logits:
        logits = arrays["logits"]
        processed, sampled, final_norm = (arrays[key] for key in ("processed_logits", "sampled_ids", "final_norm"))
        logits_input = arrays["logits_input"]
        need(logits.shape == (REQUESTS, VOCAB) and logits.dtype == np.float32 and np.isfinite(logits).all()
             and metadata["logits_source_dtype"] in ("torch.float32", "torch.bfloat16")
             and processed.shape == logits.shape and processed.dtype == np.float32
             and sampled.shape == (REQUESTS,) and sampled.dtype in (np.int32, np.int64)
             and np.all((0 <= sampled) & (sampled < VOCAB))
             and all(value.shape == (REQUESTS, HIDDEN) and value.dtype == np.uint16 and finite_bf16(value)
                     for value in (final_norm, logits_input)),
             "all 32 rows of native pre-mask and post-mask logits, final norm and tokens are required")
        stops = policy["all_stop_token_ids"]
        kept = np.ones(VOCAB, dtype=bool)
        kept[stops] = False
        need(np.isneginf(processed[:, stops]).all()
             and np.array_equal(processed[:, kept].view(np.uint32), logits[:, kept].view(np.uint32)),
             "actual sampler changed a non-EOS logit or did not apply the original min_tokens mask")
        want = [outputs[r["request_id"]][r["end"] - r["prefill_len"]] for r in layout["rows"]]
        need(sampled.tolist() == want and np.array_equal(processed[np.arange(REQUESTS), sampled], processed.max(axis=1)),
             "native sampler token differs from the output receipt or the masked argmax set")
        logits_input_different = int(np.count_nonzero(final_norm != logits_input))
        sampler_bytes = sum(value.nbytes for value in (logits, processed, sampled, final_norm, logits_input))
    else:
        need(metadata["logits_source_dtype"] is None, "unexpected logits on the first PP stage")

    counts = dict(raw_tensor_bytes=sampler_bytes,
                  kv_current_different=0, projection_binding_different=0, query_binding_different=0,
                  v_rope_different=0, projection_input_different=0, logits_input_different=logits_input_different,
                  kv_writer_input_different=0, kv_writer_slot_different=0, kv_writer_to_attention_different=0)
    for index in layer_indices:
        shapes = dict.fromkeys(FULL_ROW, (REQUESTS, HIDDEN))
        shapes["attention_kernel"] = shapes["projection_input"] = (REQUESTS, Q_HEADS * HEAD_DIM)
        if index:
            shapes["layer_residual_input"] = (REQUESTS, HIDDEN)
        values = {name: sample_tensor(arrays, index, name, shape, counts) for name, shape in shapes.items()}
        counts["projection_binding_different"] += int(np.count_nonzero(values["attention_output"] != values["projection_reduced"]))
        counts["projection_input_different"] += int(np.count_nonzero(values["attention_kernel"] != values["projection_input"]))
        if index in DETAIL_LAYERS:
            layer = metadata["layers"][str(index)]
            check_launch(layer, index, max(lengths), blocks)
            need(sample_tensor(arrays, index, "query_start_loc", (REQUESTS + 1,), counts, integer=True).tolist() == starts
                 and sample_tensor(arrays, index, "seq_lens", (REQUESTS,), counts, integer=True).tolist() == lengths
                 and set(layer["targets"]) == set(FOCUS_REQUESTS)
                 and ("writer" in layer) == write_capture(step, index),
                 f"layer {index} actual Triton layout differs")
            for rid in FOCUS_REQUESTS:
                row, request = target_row(layout, rid)
                check_request_sample(arrays, index, layer, step, request, row, starts[row], blocks, counts)
    return counts


def sample_tensor(arrays, layer, name, shape, counts, *, integer=False):
    value = arrays[f"L{layer:02d}_{name}"]
    dtype_ok = value.dtype in (np.int32, np.int64) if integer else value.dtype == np.uint16 and finite_bf16(value)
    need(value.shape == shape and dtype_ok, f"layer {layer} invalid {name} dtype or shape")
    counts["raw_tensor_bytes"] += value.nbytes
    return value


def check_request_sample(arrays, layer, metadata, step, request, row, token, blocks, counts):
    rid, length = request["request_id"], request["end"]
    need(metadata["targets"][rid] == dict(row=row, token_index=token, visible_tokens=length),
         f"layer {layer} actual Triton target differs for {rid}")
    pages = (length + BLOCK_SIZE - 1) // BLOCK_SIZE
    shapes = dict(positions=(1,), block_ids=(pages,), slot_mapping=(1,), metadata_slot_mapping=(1,),
                  visible_k=(length, KV_HEADS, HEAD_DIM), visible_v=(length, KV_HEADS, HEAD_DIM),
                  kernel_q=(Q_HEADS, HEAD_DIM))
    for side in ("before", "after"):
        for name, heads in (("q", Q_HEADS), ("k", KV_HEADS), ("v", KV_HEADS)):
            shapes[f"{name}_{side}_rope"] = (heads, HEAD_DIM)
    is_write = rid == REQUEST and write_capture(step, layer)
    if is_write:
        shapes.update(dict(write_input_k=(KV_HEADS, HEAD_DIM), write_input_v=(KV_HEADS, HEAD_DIM),
                           written_k=(KV_HEADS, HEAD_DIM), written_v=(KV_HEADS, HEAD_DIM), write_slot=(1,)))
    values = {name: sample_tensor(arrays, layer, detail_key(rid, name), shape, counts,
                                  integer=name in DETAIL_INTEGER) for name, shape in shapes.items()}
    ids = values["block_ids"].tolist()
    slot = ids[-1] * BLOCK_SIZE + (length - 1) % BLOCK_SIZE
    need(values["positions"].tolist() == [request["start"]]
         and len(set(ids)) == pages and all(0 < value < blocks for value in ids)
         and values["slot_mapping"].tolist() == values["metadata_slot_mapping"].tolist() == [slot],
         f"layer {layer} actual causal KV mapping or query positions differ for {rid}")
    for letter in ("k", "v"):
        counts["kv_current_different"] += int(np.count_nonzero(values[f"visible_{letter}"][-1] != values[f"{letter}_after_rope"]))
    counts["query_binding_different"] += int(np.count_nonzero(values["kernel_q"] != values["q_after_rope"]))
    counts["v_rope_different"] += int(np.count_nonzero(values["v_before_rope"] != values["v_after_rope"]))
    if is_write:
        writer = metadata["writer"]
        need(request["start"] == WRITE_POSITION and writer["layer_name"] == metadata["layer_name"]
             and writer["backend"] == "TritonAttentionImpl" and writer["token_index"] == token
             and writer["slot_mapping"]["shape"] == [REQUESTS]
             and writer["slot_mapping"]["dtype"] in ("torch.int32", "torch.int64")
             and all(writer[name]["shape"] == [REQUESTS, KV_HEADS, HEAD_DIM]
                     and writer[name]["dtype"] == "torch.bfloat16" for name in ("key", "value"))
             and all(writer[f"cache_{letter}"] == metadata["unified"][letter] for letter in ("k", "v")),
             "step 373 KV writer does not bind the actual Triton read cache")
        counts["kv_writer_slot_different"] += int(np.count_nonzero(values["write_slot"] != slot))
        for letter in ("k", "v"):
            counts["kv_writer_input_different"] += int(np.count_nonzero(
                values[f"write_input_{letter}"] != values[f"{letter}_after_rope"]))
            counts["kv_writer_to_attention_different"] += int(np.count_nonzero(
                values[f"written_{letter}"] != values[f"visible_{letter}"][-1]))


def validate_rank(directory, layout, role, rank, fence, installed, outputs, policy):
    folder = directory / "capture" / f"rank{rank}"
    manifest_path = folder / "capture.json"
    doc = load(manifest_path)
    layers = list(local_layers(role, rank))
    groups = doc["rope_shared_layers"]
    identity = ("rank", "pid", "uuid", "device_index", "pp_rank", "tp_rank", "ep_rank")
    need(all(doc[key] == fence[key] == installed[key] for key in identity)
         and doc["role"] == role and doc["steps"] == STEPS and doc["layers"] == layers
         and doc["dtype"] == "bfloat16" and doc["backend"] == "TRITON_ATTN" and doc["layout"] == "LBHNC"
         and all(doc[key] is value for key, value in FLAGS.items())
         and doc["sample_steps"] == list(SAMPLE_STEPS) and doc["fence_before_readback"] is True
         and groups == installed["rope_shared_layers"] and all(groups)
         and sorted(i for group in groups for i in group) == layers,
         f"rank {rank} capture, fence or RoPE owner identity differs")
    need(set(doc["layer_layouts"]) == {str(i) for i in layers}
         and all(value["shape"] == [ROLES[role][3], KV_HEADS, BLOCK_SIZE, HEAD_DIM * 2]
                 and value["dtype"] == "torch.bfloat16" for value in doc["layer_layouts"].values()),
         "loaded BF16 KV shape differs")
    trace, sample_index = folder / "layout.jsonl", folder / "samples.jsonl"
    need(digest(trace) == doc["layout_sha256"] == INPUT_HASHES[LAYOUT] and list(rows(trace)) == layout
         and digest(sample_index) == doc["sample_index_sha256"],
         f"rank {rank} frozen actual InputBatch or sample index differs")
    samples = list(rows(sample_index))
    need(tuple(item["step"] for item in samples) == SAMPLE_STEPS, "short sample step coverage differs")
    totals = {}
    files = [manifest_path, trace, sample_index]
    for sample in samples:
        arrays, metadata = load_sample(folder, sample)
        with arrays:
            for key, number in validate_sample(arrays, metadata, layout[sample["step"]], role, rank,
                                                outputs, policy).items():
                totals[key] = totals.get(key, 0) + number
        files.extend(folder / sample[key] for key in ("file", "metadata"))
    need(doc["raw_tensor_bytes"] == totals["raw_tensor_bytes"]
         and doc["bytes_written"] == sum(path.stat().st_size for path in files if path != manifest_path)
         and doc["bytes_written"] <= rank_byte_limit(role),
         "rank diagnostic byte budget or receipt differs")
    return totals, files


def validate_terminal(work, role, config, state):
    directory_name = ROLES[role][0]
    gate = load(work / "control" / f"gpu-before-{directory_name}.json")
    tracker = list(rows(work / "control/resources.jsonl"))
    need(state["status"] == "success" and state["phase"] == "finished"
         and state["worker_returncode"] == 0
         and state["worker_group_before_cleanup"] == state["worker_group_remaining"] == []
         and state["boot_id"] == config["boot_id"] and state["config_sha256"] == digest(work / "config.json")
         and state["result_sha256"] == digest(work / "result.json")
         and state["timeout_seconds"] == 7200
         and all(state["limits"][name] == config[name]
                 for name in ("host_kv_bytes", "owned_rss_cap_bytes", "work_cap_bytes", "numeric_cap_bytes"))
         and state["formal_performance_allowed"] is False,
         "attempt terminal state, configuration or original group closure differs")
    need(tracker and all(row["supervisor"]["pid"] == state["supervisor"]["pid"]
                         and row["supervisor"]["start_ticks"] == state["supervisor"]["start_ticks"] for row in tracker)
         and all(left["monotonic"] < right["monotonic"] for left, right in zip(tracker, tracker[1:]))
         and state["started_unix"] <= tracker[0]["unix_time"] <= tracker[-1]["unix_time"] <= state["finished_unix"]
         and tracker[0]["monotonic"] <= gate["started_monotonic_ns"] / 10**9 <= tracker[-1]["monotonic"]
         and all(0 <= row[field] <= config[cap] for row in tracker for field, cap in (
             ("aggregate_rss_bytes", "owned_rss_cap_bytes"), ("work_bytes", "work_cap_bytes"),
             ("numeric_bytes", "numeric_cap_bytes"),
         )), "tracker did not cover the post-hash gate and owned run within the original caps")
    after = load(work / "control/gpu-after.json")
    need(after["selected_devices_idle"] is True and after["selected_compute_rows"] == []
         and after["gpu_uuids"] == config["gpu_uuids"], "terminal selected GPUs did not clear")
    return dict(rows=len(tracker), first_unix=tracker[0]["unix_time"], last_unix=tracker[-1]["unix_time"])


def validate_marker(marker, work, state):
    from fluxmoe.replay.short_replay_driver import validate_config

    inventory = {"boot_id", "bound-config.json", "ipc-directory.txt", "ninja-version.txt", "start.utc",
                 "supervisor.exit", "supervisor.stderr", "supervisor.stdout"}
    need({path.name for path in marker.iterdir()} == inventory
         and all(path.is_file() and not path.is_symlink() for path in marker.iterdir()),
         "original single-start marker inventory differs")
    bound = marker / "bound-config.json"
    config = load(work / "config.json")
    role = load(work / "result.json")["role"]
    validate_config(role, config)
    template_name = "CONFIG_B.json" if role == "B" else "CONFIG_REFERENCE.json"
    template = load(DELIVERY_ROOT / template_name)
    need(template["boot_id"] is None and dict(template, boot_id=state["boot_id"]) == config
         and (marker / "boot_id").read_text().strip() == state["boot_id"]
         and (marker / "supervisor.exit").read_bytes() == b"0\n"
         and load(marker / "supervisor.stdout") == state
         and digest(bound) == digest(work / "config.json") == state["config_sha256"],
         "original start marker or boot-bound configuration differs")
    return {name: digest(marker / name) for name in sorted(inventory)}


def validate_registrations(layout, requests, captures, fences_by_rank, policy, role):
    prompts = {row["request_id"]: len(row["prompt_token_ids"]) for row in requests}
    registered = {(step, row["request_id"]): expected_registration(step, row["request_id"], prompts[row["request_id"]],
                                                                   row["prefill_len"], row["start"], policy)
                  for step, row in registration_rows(layout)}
    need({rid for _, rid in registered} == set(prompts), "the replay does not cover all native sampler registrations")
    for row in captures:
        fence = fences_by_rank[row["rank"]]
        want = registered if fence["pp_rank"] == (0 if role == "B" else 1) else {}
        actual = {(entry["step"], entry["request_id"]): entry for entry in row["sampler_registrations"]}
        need(all(row[key] == fence[key] for key in ("pid", "uuid", "device_index", "pp_rank", "tp_rank", "ep_rank"))
             and actual == want and len(row["sampler_registrations"]) == len(want),
             f"actual EOS/min_tokens registration or original rank differs on rank {row['rank']}")


def validate_run(work, role, config):
    from fluxmoe.tp2pp1.pp1_long_execution import _numeric_size as method_size
    from fluxmoe.tp2pp1.pp1_long_witness import _match, _read_journal
    from fluxmoe.ref4.ref4_execution import _numeric_size as reference_size

    directory_name, ranks, _layers, blocks, status = ROLES[role]
    directory = work / directory_name
    config_file = work / "config.json"
    preflight_file = work / "preflight.json"
    gate_file = work / "control" / f"gpu-before-{directory_name}.json"
    state = load(work / "control/execution.json")
    preflight, gate = load(preflight_file), load(gate_file)
    bound = gate["launch_binding"]
    inputs = work / "short-inputs"
    lineage = origin(inputs)
    host = preflight["host"]
    policy_path = directory / "sampler-policy.json"
    policy = policy_from(inputs)
    verify_checkpoint(inputs, preflight["checkpoint"])
    need(preflight["all_checkpoint_files_hashed"] is True and preflight["short_replay_role"] == role
         and preflight["input_sha256"] == INPUT_HASHES
         and preflight["target_sampler_sha256"] == lineage["target_sampler_sha256"]
         and load(policy_path) == policy == lineage["original_sampler_policy"]
         and host["node"] == runtime()["target_node"] == load(work / "control/environment.json")["node"]
         and host["boot_id"] == config["boot_id"] and 0 < host["boot_started_unix"] <= state["started_unix"]
         and state["work"] == str(own_work(role))
         and gate["admission_passed"] is True and gate["registered_processes_match"] is True
         and gate["selected_NV4"] is True and gate["gpu_memory_admissible"] is True
         and gate["selected_compute_rows"] == [] and gate["gpu_uuids"] == config["gpu_uuids"]
         and gate["observed_boot_id"] == state["boot_id"] == config["boot_id"]
         and bound["arm"] == config["arm"] and bound["attempt_id"] == state["attempt_id"]
         and bound["boot_id"] == state["boot_id"]
         and bound["supervisor"] == state["supervisor"] and bound["qualification"] == state["worker"]
         and bound["preflight_sha256"] == digest(preflight_file)
         and bound["config_sha256"] == preflight["config_sha256"] == state["config_sha256"] == digest(config_file)
         and 0 < preflight["checkpoint_hashes_finished_monotonic_ns"]
         == bound["hashes_finished_monotonic_ns"] <= gate["started_monotonic_ns"],
         "post-hash resource gate does not bind the actual short attempt")
    layout, requests, histories = read_inputs(inputs)
    installed_file = directory / "installed.json"
    fences_file = directory / "fences.json"
    installed, fences = load(installed_file), load(fences_file)
    fences_by_rank = {row["rank"]: row for row in fences}
    exits_file = directory / "worker-exits.json"
    start_file, exit_file = (work / f"{directory_name}-{name}.json" for name in ("started", "exit"))
    exits = load(exits_file)
    pid_set = {row["pid"] for row in fences}
    process_started, process_exit = load(start_file), load(exit_file)
    need(len(exits) == ranks and {row["pid"] for row in exits} == pid_set
         and all(row["exitcode"] == 0 for row in exits) and process_exit["returncode"] == 0
         and process_exit["pid"] == process_started["pid"],
         "original parent or GPU workers did not record clean exits")
    captures_file = directory / "captures.json"
    captures = load(captures_file)
    need(len(captures) == ranks and {row["pid"] for row in captures} == pid_set
         and {row["rank"] for row in captures} == set(fences_by_rank)
         and all(row["steps"] == STEPS and row["samples"] == len(SAMPLE_STEPS) and row["role"] == role
                 for row in captures), "capture finish RPC coverage differs")
    validate_registrations(layout, requests, captures, fences_by_rank, policy, role)

    role_files = [policy_path, work / "control/environment.json"]
    if role == "B":
        b_capture.validate_fences(fences, config["gpu_uuids"], initial=installed)
        admission = directory / "admission.json"
        actual_admission = load(admission)
        capture_install = actual_admission["capture_install"]
        owners = actual_admission["requests"]
        original = lineage["origins"][config["arm"]]["requests"]
        need(len(owners) == len({row["internal_id"] for row in owners}) == REQUESTS
             and all({key: row[key] for key in ("external_id", "cache_salt", "prompt_sha256")}
                     == original[request["request_id"]] and row["ordinal"] == request["ordinal"]
                     for row, request in zip(owners, requests, strict=True)), "original B request or cache salt differs")
        b_capture.validate_fences(fences, config["gpu_uuids"], initial=capture_install)
        need(all(row["controller_closed"] is True for row in captures)
             and all(row["independent_checkpoint_oracle"] is True for row in installed),
             "static B placement, checkpoint oracle or teardown differs")
        pools = sorted((directory / "host-pool").glob("host-kv-*.json"))
        pool_rows = [load(path) for path in pools]
        need(len(pools) == 2 and {row["pid"] for row in pool_rows} == pid_set
             and all(row["bytes"] == config["host_kv_bytes"] // 2 and row["shared_mmap"] is False
                     and row["distinct_buffers"] == 32 for row in pool_rows),
             "B native private host-KV allocation differs")
        kv_dir = directory / "kv"
        kv_events = _read_journal(kv_dir, "scheduler")
        need(_match(kv_events, "pool")["host_cap"] == config["host_kv_bytes"]
             and len([row for row in kv_events if row["event"] == "request"]) == REQUESTS,
             "incomplete native host-KV evidence")
        for rank in range(ranks):
            events = _read_journal(kv_dir, f"rank-{rank}")
            pool = _match(events, "pool", rank=rank, tp_rank=rank, pp_rank=0)
            need(pool["gpu_blocks"] == blocks and pool["pid"] == fences_by_rank[rank]["pid"]
                 and pool["pinned"] is True and pool["shared_mmap"] is False
                 and pool["host_pool_bytes"] == config["host_kv_bytes"] // 2,
                 "B rank pool evidence differs")
        role_files.extend([admission, *pools, *(kv_dir / f"{name}.jsonl" for name in ("scheduler", "rank-0", "rank-1"))])
    else:
        resident_capture.validate_fences(fences, config["gpu_uuids"], initial=installed)
        capture_install = installed
        predecessor = work / "paired-B.json"
        need(load(predecessor) == preflight["paired_b"] and preflight["paired_b"]["group_closed"] is True
             and preflight["paired_b"]["reference_host"] == host
             and all(row["model_resident_bf16"] is True and row["resident_kv_blocks"] == blocks for row in installed),
             "resident BF16 rank binding or paired B fence differs")
        role_files.append(predecessor)

    short_result_file = directory / "short-result.json"
    short = load(short_result_file)
    need(short["status"] == "prefix_completed"
         and [short[k] for k in ("steps", "requests", "input_tokens", "predictions", "explicit_drain_requests")]
         == [STEPS, REQUESTS, INPUT_TOKENS, PREDICTIONS, 0]
         and 0 <= short["drain_steps"] <= 128, "full native workload or drain differs")
    outputs_file = directory / "outputs.json"
    outputs = load(outputs_file)
    expected_ends = {row["request_id"]: row["end"] for frame in layout for row in frame["rows"]}
    need(list(outputs) == [row["request_id"] for row in requests]
         and sum(map(len, outputs.values())) == PREDICTIONS
         and all(len(tokens) == expected_ends[key] - len(requests[index]["prompt_token_ids"]) + 1
                 and all(type(token) is int and 0 <= token < VOCAB for token in tokens)
                 for index, (key, tokens) in enumerate(outputs.items())), "complete native sampler history differs")
    by_rank, paths = [], []
    installed_by_rank = {row["rank"]: row for row in capture_install}
    for rank in range(ranks):
        totals, files = validate_rank(directory, layout, role, rank, fences_by_rank[rank],
                                      installed_by_rank[rank], outputs, policy)
        by_rank.append(totals)
        paths.extend(files)
    size = (method_size if role == "B" else reference_size)(work)
    need(size <= config["numeric_cap_bytes"], "raw numeric evidence exceeds original budget")
    paths.extend([preflight_file, gate_file, installed_file, fences_file, captures_file, exits_file,
                  short_result_file, start_file, exit_file, outputs_file, directory / "engine-options.json",
                  work / f"{directory_name}-launch.json", *role_files, *(work / "short-inputs" / name for name in INPUT_HASHES)])
    return dict(status=status, role=role, ranks=ranks, steps=STEPS, requests=REQUESTS,
                predictions=PREDICTIONS, raw_numeric_bytes=size, capture_counts_by_rank=by_rank,
                independent_BF16_reference="pending" if role == "B" else "captured_pending_offline_numeric_gate",
                **FLAGS), paths


def recovered_run(root, role, marker, expected_receipt_sha):
    from fluxmoe.tp2pp1 import pp1_long_execution as method_exec
    from fluxmoe.ref4 import ref4_execution as reference_exec

    receipt = load(root / "receipt.json")
    verification = load(root / "verification.json")
    manifest = load(root / "manifest.json")
    work = root / "evidence"
    execution = method_exec if role == "B" else reference_exec
    schema = execution.SCHEMA
    need(receipt["schema"] == manifest["schema"] == schema
         and verification["status"] == "TRANSPORT_VERIFIED"
         and receipt["attempt_status"] == manifest["attempt_status"] == verification["attempt_status"] == "success"
         and receipt["transport_only"] is verification["transport_only"] is True
         and verification["receipt_sha256"] == digest(root / "receipt.json") == expected_receipt_sha
         and receipt["file_count"] == verification["file_count"] == len(manifest["files"])
         and receipt["raw_bytes"] == verification["raw_bytes"]
         and receipt["formal_performance_allowed"] is manifest["formal_performance_allowed"]
         is verification["formal_performance_allowed"] is False
         and receipt["manifest_sha256"] == digest(root / "manifest.json"),
         "paired comparison requires verified successful transport")
    config, state, result = (load(work / name) for name in ("config.json", "control/execution.json", "result.json"))
    audit, paths = validate_run(work, role, config)
    tracker = validate_terminal(work, role, config, state)
    validate_marker(marker, work, state)
    need(all(result[key] == value for key, value in audit.items())
         and result["config_sha256"] == digest(work / "config.json")
         and execution._read_pass_result(work, result["config_sha256"]) == state["result_sha256"],
         "captured run result differs on readback")
    for path in [*paths, work / "short-audit.json", work / "control/resources.jsonl",
                 work / "control/execution.json", work / "control/gpu-after.json", work / "result.json", work / "config.json"]:
        member = path.relative_to(work).as_posix()
        expected = manifest["files"]["evidence/" + member]
        actual = digest(path)
        need(expected["bytes"] == path.stat().st_size and expected["sha256"] == actual,
             f"transported diagnostic member changed: {member}")
        if path in paths or path.name == "short-audit.json":
            need(result["evidence"].get(member) == actual, f"run result did not bind {member}")
    return work, state, result, tracker


def float_values(values):
    if values.dtype == np.uint16:
        return (values.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return values.astype(np.float64)


def difference(method, reference, tolerance):
    need(method.shape == reference.shape and method.dtype == reference.dtype, "numeric counterpart shape differs")
    bits = method != reference if method.dtype == np.uint16 else method.view(np.uint32) != reference.view(np.uint32)
    a, b = map(float_values, (method, reference))
    absolute = np.abs(a - b)
    nonzero = b != 0
    relative = np.divide(absolute, np.abs(b), out=np.zeros_like(absolute), where=nonzero)
    outside = bits
    if tolerance is not None:
        atol, rtol = tolerance
        outside = absolute > atol + rtol * np.abs(b)
    return dict(values=method.size, different_elements=int(bits.sum()),
                outside_elements=int(np.count_nonzero(outside)),
                max_abs=float(absolute.max()), rms=float(np.sqrt(np.mean(absolute ** 2))),
                max_relative_at_nonzero_reference=float(relative.max()))


def top_two(logits):
    indices = np.argsort(-logits, kind="stable")[:2]
    return dict(top1=int(indices[0]), top2=int(indices[1]), gap=float(logits[indices[0]] - logits[indices[1]]))


def batch_difference(actual, reference, tolerance, focus=None):
    need(actual.ndim == reference.ndim == 2 and actual.shape[0] == REQUESTS,
         "batch tensor does not cover all sampled requests")
    values, expected = map(float_values, (actual, reference))
    atol, rtol = tolerance
    outside = np.abs(values - expected) > atol + rtol * np.abs(expected)
    row_bits = np.flatnonzero((actual != reference).any(axis=1))
    row_outside = np.flatnonzero(outside.any(axis=1))
    result = dict(**difference(actual, reference, tolerance),
                  request_rows_outside=row_outside.tolist(), request_rows_with_bit_differences=row_bits.tolist())
    if focus is not None:
        result["focus"] = difference(actual[focus], reference[focus], tolerance)
    return result


def projection_site(b_arrays, r_arrays, layer, focus):
    stage_equal, replicated = {}, {}
    for stage in ("projection_input", "projection_local", "projection_reduced"):
        key = f"L{layer:02d}_{stage}"
        method = [rank[key][focus] for rank in b_arrays]
        reference = [rank[key][focus] for rank in r_arrays]
        stage_equal[stage] = [np.array_equal(a, b) for a, b in zip(method, reference, strict=True)]
        if stage == "projection_reduced":
            replicated = dict(B=np.array_equal(*method), reference=np.array_equal(*reference))
    first = next((stage for stage, equal in stage_equal.items() if not all(equal)), None)
    if not all(replicated.values()):
        first = "TP_reduced_output_differs_within_an_arm"
    return dict(first_observed_boundary=first, equal_by_tp=stage_equal, reduced_replicated=replicated)


def note_difference(first, record, *, historical_kv=False):
    diff = record.get("focus", record)
    if first["first_bit_difference"] is None and diff["different_elements"]:
        first["first_bit_difference"] = record
    violation = diff["different_elements" if historical_kv else "outside_elements"]
    if first["first_outside"] is None and violation:
        first["first_outside"] = record


def compare_batch(actual, reference, tolerance, focus_rows):
    return dict(**batch_difference(actual, reference, tolerance), focus_by_request={
        rid: difference(actual[row], reference[row], tolerance) for rid, row in focus_rows.items()
    })


def compare_boundary(stage, arrays, layer, step, rank, trace, focus_rows):
    prefix = f"L{layer:02d}_"
    a, b = arrays
    where = dict(step=step, layer=layer, stage=stage, tp_rank=rank)
    if stage in FULL_ROW or stage == "layer_residual_input":
        kind = "attention" if stage == "attention_kernel" else "activation"
        tolerance = TOLERANCES["attention" if kind == "attention" else "strict"]
        metric = compare_batch(a[prefix + stage], b[prefix + stage], tolerance, focus_rows)
        return [dict(where, kind=kind, **metric)]
    if layer not in DETAIL_LAYERS:
        return []
    result = []
    for rid in FOCUS_REQUESTS:
        current = stage.startswith("current_")
        name = f"visible_{stage[-1]}" if current else stage
        key = prefix + detail_key(rid, name)
        if key not in a:
            continue
        actual, reference = a[key], b[key]
        if stage in KV:
            actual, reference = (actual[-1], reference[-1]) if current else (actual[:-1], reference[:-1])
        kind = ("current_kv" if current else "historical_kv") if stage in KV else (
            "kv_writer" if stage.startswith(("write_input_", "written_")) else "activation")
        metric = difference(actual, reference, TOLERANCES["strict"] if kind == "activation" else None)
        if kind == "historical_kv":
            metric["different_history_positions"] = np.flatnonzero((actual != reference).any(axis=(1, 2))).tolist()
        result.append(dict(where, kind=kind, request_id=rid,
                           position=trace["rows"][focus_rows[rid]]["start"], **metric))
    return result


def record_boundaries(earliest, focus, record):
    bitwise = record["kind"] in {"current_kv", "historical_kv", "kv_writer"}
    for rid, metrics in record.get("focus_by_request", {}).items():
        note_difference(focus[rid], dict(record, focus=metrics), historical_kv=bitwise)
    if record.get("request_id") in focus:
        note_difference(focus[record["request_id"]], record, historical_kv=bitwise)
    note_difference(earliest, record, historical_kv=bitwise)


def launch_selection(layer):
    call = layer["launch"]["attention"]
    return dict(grid=call["grid"], compiled=call["compiled"],
                **{name: call["arguments"][name] for name in ("IS_3D", "TILE_SIZE", "BLOCK_Q", "USE_TD")})


def compare_samples(b_work, r_work, layout):
    from contextlib import ExitStack

    metrics, logits, launches, projections, pipeline = [], [], [], [], []
    focus_boundaries = {}
    earliest = dict(first_bit_difference=None, first_outside=None)
    for step in SAMPLE_STEPS:
        focus_rows = {rid: target_row(layout[step], rid)[0] for rid in FOCUS_REQUESTS}
        focus = focus_boundaries[str(step)] = {
            rid: dict(request_id=rid, position=layout[step]["rows"][row]["start"],
                      first_bit_difference=None, first_outside=None) for rid, row in focus_rows.items()
        }
        with ExitStack() as stack:
            pairs = {}
            for role, work in (("B", b_work), ("reference", r_work)):
                directory, ranks = ROLES[role][:2]
                for rank in range(ranks):
                    folder = work / directory / "capture" / f"rank{rank}"
                    sample = next(item for item in rows(folder / "samples.jsonl") if item["step"] == step)
                    arrays, meta = load_sample(folder, sample)
                    pairs[role, rank] = stack.enter_context(arrays), meta
            for tp in range(2):
                for role, up, down in (("B", tp, tp), ("reference", tp, 2 + tp)):
                    outgoing, incoming = pairs[role, up][0], pairs[role, down][0]
                    pipeline.append(dict(step=step, role=role, tp_rank=tp, **{
                        name: int(np.count_nonzero(outgoing[out] != incoming[into]))
                        for name, out, into in (
                            ("hidden_different_bits", "L15_layer_output", "L16_layer_input"),
                            ("residual_different_bits", "L15_layer_residual", "L16_layer_residual_input"),
                        )
                    }))
            for layer in range(32):
                method = [pairs["B", tp][0] for tp in range(2)]
                resident = [pairs["reference", layer // 16 * 2 + tp][0] for tp in range(2)]
                for rid, row in focus_rows.items():
                    projections.append(dict(step=step, layer=layer, request_id=rid,
                                            **projection_site(method, resident, layer, row)))
                if layer in DETAIL_LAYERS:
                    for tp in range(2):
                        meta = {role: pairs[role, tp][1]["layers"][str(layer)] for role in ("B", "reference")}
                        summary = {role: launch_selection(record) for role, record in meta.items()}
                        if summary["B"] != summary["reference"]:
                            launches.append(dict(step=step, layer=layer, tp_rank=tp, **summary))
                for stage in TENSOR_ORDER:
                    if layer == 0 and stage == "layer_residual_input":
                        continue
                    for tp in range(2):
                        for record in compare_boundary(stage, (method[tp], resident[tp]), layer, step, tp,
                                                       layout[step], focus_rows):
                            metrics.append(record)
                            record_boundaries(earliest, focus, record)
            for tp in range(2):
                method, resident = (pairs[key][0] for key in (("B", tp), ("reference", 2 + tp)))
                for stage in ("final_norm", "logits_input"):
                    norm = dict(step=step, stage=stage, tp_rank=tp, kind="activation",
                                **compare_batch(method[stage], resident[stage], TOLERANCES["strict"], focus_rows))
                    metrics.append(norm)
                    record_boundaries(earliest, focus, norm)
                a, b = method["logits"], resident["logits"]
                a_masked, b_masked = method["processed_logits"], resident["processed_logits"]
                a_ids, b_ids = method["sampled_ids"], resident["sampled_ids"]
                if tp == 1:
                    for role, arrays, peer_rank in (("B", method, 0), ("reference", resident, 2)):
                        peer = pairs[role, peer_rank][0]
                        need(all(arrays[k].tobytes() == peer[k].tobytes()
                                 for k in ("logits", "processed_logits", "sampled_ids")),
                             f"{role} TP replicas disagree on full logits or native tokens at step {step}")
                for index, row in enumerate(layout[step]["rows"]):
                    record = dict(step=step, stage="logits", kind="logits", request_id=row["request_id"], tp_rank=tp,
                                  position=row["start"], B=top_two(a[index]), reference=top_two(b[index]),
                                  masked_B=top_two(a_masked[index]), masked_reference=top_two(b_masked[index]),
                                  native_B_token=int(a_ids[index]), native_reference_token=int(b_ids[index]),
                                  **difference(a[index], b[index], TOLERANCES["strict"]))
                    logits.append(record)
                    record_boundaries(earliest, focus, record)
    return metrics, logits, launches, projections, pipeline, focus_boundaries, earliest


def compare_write_to_read(b_work, r_work, plan):
    from contextlib import ExitStack

    logical_page, offset = divmod(WRITE_POSITION, BLOCK_SIZE)
    prefix = f"L{WRITE_LAYER:02d}_" + detail_key(REQUEST, "")
    prior = plan["step394_position459_sha256"]
    comparisons = []
    for tp in range(2):
        with ExitStack() as stack:
            samples, mapping = {}, {}
            for role, work in (("B", b_work), ("reference", r_work)):
                folder = work / ROLES[role][0] / "capture" / f"rank{tp}"
                for row in rows(folder / "samples.jsonl"):
                    if row["step"] in (WRITE_STEP, READ_STEP):
                        arrays, _ = load_sample(folder, row)
                        samples[role, row["step"]] = stack.enter_context(arrays)
                written, read = samples[role, WRITE_STEP], samples[role, READ_STEP]
                write_page, read_page = (int(arrays[prefix + "block_ids"][logical_page]) for arrays in (written, read))
                writer_slot = int(written[prefix + "write_slot"][0])
                mapping[role] = dict(writer_slot=writer_slot, write_physical_page=write_page,
                                     next_read_physical_page=read_page, same_physical_page=write_page == read_page,
                                     slot_matches_write_page=writer_slot == write_page * BLOCK_SIZE + offset)
            tensors = {}
            for letter in ("k", "v"):
                by_role, within = {}, {}
                for role in ("B", "reference"):
                    written, read = samples[role, WRITE_STEP], samples[role, READ_STEP]
                    stages = by_role[role] = dict(
                        writer_input=written[prefix + f"write_input_{letter}"],
                        post_store=written[prefix + f"written_{letter}"],
                        same_step_attention=written[prefix + f"visible_{letter}"][WRITE_POSITION],
                        next_step_attention=read[prefix + f"visible_{letter}"][WRITE_POSITION],
                    )
                    hashes = {name: sha256(value.tobytes()).hexdigest() for name, value in stages.items()}
                    within[role] = dict(
                        writer_to_store=difference(stages["writer_input"], stages["post_store"], None),
                        store_to_same_step=difference(stages["post_store"], stages["same_step_attention"], None),
                        store_to_next_step=difference(stages["post_store"], stages["next_step_attention"], None),
                        stage_sha256=hashes, prior_step394_sha256=prior[role][str(tp)][letter],
                        next_read_matches_prior_step394=hashes["next_step_attention"] == prior[role][str(tp)][letter],
                    )
                across = {name: difference(value, by_role["reference"][name], None)
                          for name, value in by_role["B"].items()}
                tensors[letter] = dict(cross_arm=across, within_arm=within, first_cross_arm_bit_difference=next(
                    (name for name, metric in across.items() if metric["different_elements"]), None))
            comparisons.append(dict(tp_rank=tp, mapping=mapping, tensors=tensors))
    return dict(request_id=REQUEST, layer=WRITE_LAYER, position=WRITE_POSITION, logical_page=logical_page,
                slot_in_page=offset, write_step=WRITE_STEP, next_read_step=READ_STEP, by_tp=comparisons)


def pair(b_root, r_root, b_marker, r_marker, b_receipt_sha, r_receipt_sha):
    b, bs, br, b_tracker = recovered_run(b_root, "B", b_marker, b_receipt_sha)
    r, rs, rr, r_tracker = recovered_run(r_root, "reference", r_marker, r_receipt_sha)
    bound = load(r / "paired-B.json")
    host = load(r / "preflight.json")["host"]
    # 参考臂是此前紧跟旧 B attempt 运行的那一次，新 B 与其对比
    need(bound["attempt_id"] == runtime()["reference_paired_B_attempt"] != bs["attempt_id"]
         and bs["attempt_id"] != rs["attempt_id"] and rs["boot_id"] == host["boot_id"],
         "reference is not the recovered run paired with the earlier B attempt")
    layout, requests, histories = read_inputs(b / "short-inputs")
    historical = origin(b / "short-inputs")
    prior_reference = load(b / "short-inputs" / REFERENCE_PREDICTIONS)
    b_out, r_out = load(b / "method/outputs.json"), load(r / "reference/outputs.json")
    greedy_first, b_changed, r_changed = None, [], []
    prompt_sizes = {row["request_id"]: len(row["prompt_token_ids"]) for row in requests}
    greedy_different = 0
    for step in layout:
        for row in step["rows"]:
            rid, end = row["request_id"], row["end"]
            if end < row["prefill_len"]:
                continue
            ordinal = end - prompt_sizes[rid]
            a, c = b_out[rid][ordinal], r_out[rid][ordinal]
            position = dict(step=step["step"], request_id=rid, output_ordinal=ordinal + 1, position=end - 1)
            if a != histories[rid][end]:
                b_changed.append(dict(position, original=histories[rid][end], current=a))
            if c != prior_reference[rid][ordinal]:
                r_changed.append(dict(position, original=prior_reference[rid][ordinal], current=c))
            if a != c:
                greedy_different += 1
                if greedy_first is None:
                    greedy_first = dict(step=step["step"], request_id=rid, output_ordinal=ordinal + 1,
                                        B=a, reference=c, position=end - 1)
    metrics, logits, launches, projections, pipeline, focus, first = compare_samples(b, r, layout)
    write_read = compare_write_to_read(b, r, load(b / "short-inputs" / PLAN))
    writer_tensors = [entry for tp in write_read["by_tp"] for entry in tp["tensors"].values()]
    binding_failures = {key: sum(item[key] for result in (br, rr) for item in result["capture_counts_by_rank"])
                        for key in ("kv_current_different", "projection_binding_different",
                                    "query_binding_different", "v_rope_different", "projection_input_different",
                                    "logits_input_different", "kv_writer_input_different", "kv_writer_slot_different",
                                    "kv_writer_to_attention_different")}
    for boundary in ("writer_to_store", "store_to_next_step"):
        binding_failures[boundary] = sum(arm[boundary]["different_elements"] for item in writer_tensors
                                         for arm in item["within_arm"].values())
    binding_failures["reduced_TP_replicas"] = sum(not all(row["reduced_replicated"].values()) for row in projections)
    binding_failures["layer15_to_16"] = sum(row["hidden_different_bits"] + row["residual_different_bits"]
                                           for row in pipeline)
    failed = {key: sum(row["outside_elements"] > 0 for row in metrics if row["kind"] == key)
              for key in ("attention", "activation")}
    failed["historical_kv"] = sum(row["different_elements"] > 0 for row in metrics if row["kind"] == "historical_kv")
    failed["current_kv"] = sum(row["different_elements"] > 0 for row in metrics if row["kind"] == "current_kv")
    failed["kv_writer"] = sum(row["different_elements"] > 0 for row in metrics if row["kind"] == "kv_writer")
    failed["position459_next_read"] = sum(item["cross_arm"]["next_step_attention"]["different_elements"] > 0
                                         for item in writer_tensors)
    failed["logits"] = sum(row["outside_elements"] > 0 for row in logits)
    failed["greedy"] = greedy_different
    reproduced = (greedy_different == 1 and greedy_first == historical["expected_first_greedy_difference"]
                  and not (b_changed or r_changed))
    return dict(status="SHORT_DIAGNOSTIC_NUMERIC_DIFFERENCES" if any([*failed.values(), *binding_failures.values()])
                else "SHORT_DIAGNOSTIC_NUMERIC_MATCH",
                historical_step395_reproduced=reproduced,
                expected_first_greedy_difference=historical["expected_first_greedy_difference"],
                B_predictions_changed_vs_long=b_changed, reference_predictions_changed_vs_long=r_changed,
                focus_boundaries_by_step=focus, projection_boundaries=projections,
                layer15_to_16_boundaries=pipeline,
                first_recorded_bit_difference=first["first_bit_difference"], first_recorded_outside=first["first_outside"],
                first_greedy_difference=greedy_first, failed_rows_or_positions=failed,
                within_arm_bit_differences=binding_failures, layers=metrics, logits=logits,
                request15_layer11_write_to_read=write_read,
                request16_layer2_rope_and_kv=[row for row in metrics if row.get("request_id") == SECOND_REQUEST
                                              and row.get("layer") == 2],
                different_Triton_launches=launches, steps=STEPS, requests=REQUESTS,
                sample_steps=SAMPLE_STEPS, detailed_layers=list(DETAIL_LAYERS),
                sampled_logit_rows_per_final_tp=REQUESTS * len(SAMPLE_STEPS),
                predictions=PREDICTIONS, B_tracker=b_tracker, reference_tracker=r_tracker, boot_pair=bound,
                checkpoint_manifest_sha256=load(b / "preflight.json")["checkpoint"]["manifest_sha256"],
                sampler_policy=policy_from(b / "short-inputs"),
                tolerances=TOLERANCES, historical_kv_bitwise=True, **FLAGS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--B", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--B-marker", required=True, type=Path)
    parser.add_argument("--reference-marker", required=True, type=Path)
    parser.add_argument("--B-receipt-sha256", required=True)
    parser.add_argument("--reference-receipt-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    need(not args.output.exists() and not args.output.is_symlink(), "audit output path must be new")
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run the numerical audit on CPU")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (3 * 2**30,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    result = pair(args.B, args.reference, args.B_marker, args.reference_marker,
                  args.B_receipt_sha256, args.reference_receipt_sha256)
    write_json(args.output, result)
    print(result["status"])
    return 1 if result["status"] == "SHORT_DIAGNOSTIC_NUMERIC_DIFFERENCES" or not result["historical_step395_reproduced"] else 0


if __name__ == "__main__":
    sys.exit(main())
