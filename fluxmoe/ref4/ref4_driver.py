"""Run one independent, fully resident TP2/PP2 BF16 replay."""

import argparse
from importlib import util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from fluxmoe.tp2pp1.pp1_long_driver import (
    CHECKPOINTS, SOURCE_CONTRACT_SHA256, WORKLOAD_SHA256, check_installation,
    checkpoint_inventory, digest, read_json, read_workload, require, write_bytes, write_json,
)
from fluxmoe.ref4.ref4_schedule import ReplaySchedule

GIB = 2**30
FLAGS = {"formal_performance_allowed": False, "full_model_audit_passed": False}
LIMITS = dict(owned_rss_cap_bytes=160 * GIB, work_cap_bytes=16 * GIB,
              numeric_cap_bytes=3 * GIB, host_kv_bytes=0)
GPU_UUIDS = (
    "GPU-e81a0988-c3ff-59b8-8589-bee2898ca21e",
    "GPU-52772f42-b234-dfc4-8f1d-dd535086e8ee",
    "GPU-49a16f24-98bf-794a-4ad0-e62d6dff5dec",
    "GPU-ea48857b-eef3-58d7-2b1d-02dc57f56d46",
)
INPUT_NAMES = {
    "REFERENCE_PLAN.json", "REQUEST_MANIFEST.json", "TARGET_KV_CAPABILITY.json",
    "REPLAY_VLLM_SHA256.json", "METHOD_BINDING.json", "REPLAY_LAYOUT.jsonl",
    "REPLAY_HISTORIES.json", "REPLAY_ANCHORS.json",
}
PASS = "PP2_RESIDENT_BF16_REPLAY_CAPTURED"


def validate_config(config):
    import re

    fields = {"schema", "gpu_uuids", "boot_id", "gpu_blocks", "checkpoint", "inputs",
              "request_manifest", "source_contract", "input_sha256", *LIMITS}
    require(set(config) == fields and config["schema"] == 1 and config["gpu_blocks"] == 10240,
            "unknown configuration or invalid 5 GiB resident KV pool")
    require(tuple(config["gpu_uuids"]) == GPU_UUIDS
            and all(config[k] == value for k,value in LIMITS.items())
            and re.fullmatch(r"[a-f0-9-]{36}", config["boot_id"]),
            "four ordered A40s, boot and original resource caps required")
    inputs = Path(config["inputs"])
    require(inputs.is_absolute() and Path(config["checkpoint"]).is_absolute()
            and Path(config["request_manifest"]) == inputs / "REQUEST_MANIFEST.json"
            and Path(config["source_contract"]) == inputs / "TARGET_KV_CAPABILITY.json",
            "inputs must belong to the same immutable package")
    hashes = config["input_sha256"]
    require(set(hashes) == INPUT_NAMES and all(re.fullmatch(r"[a-f0-9]{64}", value) for value in hashes.values())
            and hashes["REQUEST_MANIFEST.json"] == WORKLOAD_SHA256
            and hashes["TARGET_KV_CAPABILITY.json"] == SOURCE_CONTRACT_SHA256,
            "frozen reference input inventory differs")


def replay_inputs(config, work):
    source = work / "inputs"
    require(all(digest(source / name) == expected for name,expected in config["input_sha256"].items()),
            "staged reference input changed")
    binding = read_json(source / "METHOD_BINDING.json")
    for arm in ("H", "B"):
        row = binding[arm]
        require(row["rank_fences"] == 2 and row["worker_group_closed"] is True
                and row["boot_id"] == config["boot_id"], f"{arm} lacks real method fences and closure")
    require(binding["H"]["attempt_id"] != binding["B"]["attempt_id"]
            and binding["steps"] == 6207 and binding["requests"] == 32
            and binding["token_positions"] == 131072 and binding["restore_anchors"] == 17
            and binding["duplicate_prediction_positions"] == 0 and binding["samples_per_rank"] == 209
            and binding["layout_sha256"] == config["input_sha256"]["REPLAY_LAYOUT.jsonl"]
            and binding["histories_sha256"] == config["input_sha256"]["REPLAY_HISTORIES.json"]
            and binding["anchors_sha256"] == config["input_sha256"]["REPLAY_ANCHORS.json"]
            and binding["request_manifest_sha256"] == WORKLOAD_SHA256,
            "common real PP1 trace, history or restore evidence differs")
    return source, binding


def verify_installation(config):
    inputs = Path(config["inputs"])
    versions = check_installation(read_json(inputs / "TARGET_KV_CAPABILITY.json"))
    spec = util.find_spec("vllm")
    root = Path(spec.origin).parent
    sources = read_json(inputs / "REPLAY_VLLM_SHA256.json")
    require(len(sources) == 9 and all(digest(root / name) == value for name,value in sources.items()),
            "installed vLLM replay ABI differs")
    return versions


def engine_options(config, source):
    plan = read_json(source / "REFERENCE_PLAN.json")
    options = plan["reference_engine_config"]
    require(plan["reference_GPU_uuids"] == config["gpu_uuids"]
            and options["dtype"] == "bfloat16"
            and (options["tensor_parallel_size"],options["pipeline_parallel_size"]) == (2,2)
            and options["kv_cache_memory_bytes"] == 5*GIB
            and not options["enable_prefix_caching"] and not options["async_scheduling"],
            "frozen independent BF16 TP2/PP2 plan differs")
    return dict(options, model=config["checkpoint"], tokenizer=config["checkpoint"],
                trust_remote_code=False, load_format="safetensors", generation_config="vllm",
                kv_cache_dtype="auto", data_parallel_size=1,
                num_gpu_blocks_override=config["gpu_blocks"], shutdown_timeout=20)


def admit_workers(config, work):
    from fluxmoe.ref4.ref4_execution import SCHEMA, _query_gpu

    control = work / "control"
    state = read_json(control / "execution.json")
    preflight = work / "preflight.json"
    record = read_json(preflight)
    require(state["schema"] == SCHEMA and state["phase"] == "qualification"
            and state["status"] == "running" and state["work"] == str(work)
            and state["gpu_uuids"] == config["gpu_uuids"] and state["limits"] == LIMITS
            and state["boot_id"] == config["boot_id"]
            and record["all_checkpoint_files_hashed"] is True
            and record["config_sha256"] == state["config_sha256"] == digest(work / "config.json"),
            "reference requires original registered parent and model hash completion")
    binding = dict(arm="reference", boot_id=state["boot_id"], attempt_id=state["attempt_id"],
                   supervisor=state["supervisor"], qualification=state["worker"],
                   hashes_finished_monotonic_ns=record["checkpoint_hashes_finished_monotonic_ns"],
                   preflight_sha256=digest(preflight), config_sha256=state["config_sha256"])
    _query_gpu(control, "before-reference", config["gpu_uuids"], LIMITS, launch_binding=binding)


def close_engine(engine, directory):
    workers = [handle.proc for handle in engine.model_executor.workers]
    try:
        engine.engine_core.shutdown()
    finally:
        for worker in workers:
            worker.join(timeout=5)
        exits = [{"pid": p.pid, "exitcode": p.exitcode} for p in workers]
        write_json(directory / "worker-exits.json", exits)
    require(len(exits) == 4 and all(row["exitcode"] == 0 for row in exits),
            "missing four clean original-parent GPU worker exits")


def execute_reference(config, work):
    from vllm import LLM, SamplingParams
    from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
    from vllm.v1.engine.core_client import InprocClient
    from fluxmoe.ref4 import ref4_capture as capture

    source, binding = replay_inputs(config, work)
    workload = read_workload(config)
    require(checkpoint_inventory(config["checkpoint"], workload) == read_json(work / "preflight.json")["checkpoint"],
            "checkpoint inventory changed after full hash")
    directory = work / "reference"
    directory.mkdir()
    root = directory / "capture"
    root.mkdir()
    layout_path = source / "REPLAY_LAYOUT.jsonl"
    histories = read_json(source / "REPLAY_HISTORIES.json")
    anchors = read_json(source / "REPLAY_ANCHORS.json")
    sampling = SamplingParams(temperature=0.0, n=1, seed=27415, ignore_eos=True,
                              min_tokens=4096, max_tokens=4096, detokenize=False,
                              skip_reading_prefix_cache=False)
    schedule = ReplaySchedule(workload["requests"], histories, sampling,
                              NewRequestData, CachedRequestData, SchedulerOutput)
    require(sum(map(len,schedule.blocks.values())) == 8305, "resident block allocation differs")
    options = engine_options(config, source)
    write_json(directory / "engine-options.json", options)
    llm = None
    try:
        admit_workers(config, work)
        llm = LLM(**options)
        engine = llm.llm_engine
        require(isinstance(engine.engine_core, InprocClient), "reference parent must own all rank children")
        core = engine.engine_core.engine_core
        require(not core.async_scheduling and not core.batch_queue and not core.scheduler.has_requests(),
                "reference requires a dedicated idle serial executor")
        installed = llm.collective_rpc(capture.install, args=(
            str(root), workload["requests"], CHECKPOINTS, CHECKPOINTS[-1],
            anchors, str(layout_path), schedule.blocks,
        ))
        write_json(directory / "installed.json", installed)
        executor = engine.model_executor
        with layout_path.open() as stream:
            for layout in map(json.loads, stream):
                native = schedule.make(layout)
                require(executor.execute_model(native) is None, "resident executor omitted native sampler")
                schedule.observe(layout, executor.sample_tokens(None))
                if schedule.step == 1 or schedule.step % 64 == 0:
                    write_json(directory / "progress.json",
                               {"steps": schedule.step, "expected_steps": binding["steps"],
                                "observed_predictions": sum(map(len,schedule.predicted.values()))})
        require(schedule.step == binding["steps"], "reference step coverage differs")
        require(executor.execute_model(schedule.finish()) is not None, "native request drain failed")
        fences = llm.collective_rpc(capture.fence)
        capture.validate_fences(fences, config["gpu_uuids"], initial=installed)
        write_json(directory / "fences.json", fences)
        captures = llm.collective_rpc(capture.finish)
        write_json(directory / "captures.json", captures)
        write_json(directory / "outputs.json", schedule.predicted)
    finally:
        if llm is not None:
            original = sys.exception()
            try:
                close_engine(llm.llm_engine, directory)
            except Exception as cleanup:
                if original is None:
                    raise
                original.add_note(f"reference teardown also failed: {cleanup!r}")
    write_json(directory / "replay-result.json", {
        "status": "resident_replay_completed", "steps": schedule.step, "requests": len(schedule.predicted),
        "predictions": sum(map(len,schedule.predicted.values())), "ranks": len(fences),
    })


def verify_completed(config, work):
    from fluxmoe.ref4.ref4_capture import validate_fences
    from fluxmoe.ref4.ref4_execution import _numeric_size

    source, binding = replay_inputs(config, work)
    reference = work / "reference"
    status = read_json(reference / "replay-result.json")
    require(status == {"status":"resident_replay_completed", "steps":6207, "requests":32,
                       "predictions":131072, "ranks":4}, "reference did not complete the frozen workload")
    installed = read_json(reference / "installed.json")
    fences = validate_fences(read_json(reference / "fences.json"),config["gpu_uuids"],initial=installed)
    require(all(row["model_resident_bf16"] is True and row["resident_kv_blocks"] == 10240 for row in installed),
            "actual independent weights or resident KV binding differs")
    exits = read_json(reference / "worker-exits.json")
    require({row["pid"] for row in exits} == {row["pid"] for row in fences}
            and len(exits) == 4 and all(row["exitcode"] == 0 for row in exits)
            and read_json(work / "reference-exit.json")["returncode"] == 0,
            "reference original parent exit evidence differs")
    state = read_json(work / "control/execution.json")
    gate = read_json(work / "control/gpu-before-reference.json")
    preflight = read_json(work / "preflight.json")
    launch = gate["launch_binding"]
    require(gate["admission_passed"] is True and gate["registered_processes_match"] is True
            and gate["selected_NV4"] is True and gate["selected_compute_rows"] == []
            and gate["gpu_uuids"] == config["gpu_uuids"] and gate["observed_boot_id"] == config["boot_id"]
            and launch["attempt_id"] == state["attempt_id"] and launch["supervisor"] == state["supervisor"]
            and launch["qualification"] == state["worker"]
            and launch["preflight_sha256"] == digest(work / "preflight.json")
            and launch["config_sha256"] == state["config_sha256"] == digest(work / "config.json")
            and preflight["checkpoint_hashes_finished_monotonic_ns"] <= gate["started_monotonic_ns"],
            "reference post-hash admission is not bound to the actual attempt")
    for rank in range(4):
        folder = reference / "capture" / f"rank{rank}"
        manifest = read_json(folder / "capture.json")
        require(manifest["pid"] == fences[rank]["pid"] and manifest["steps"] == binding["steps"]
                and digest(folder / "layout.jsonl") == manifest["layout_sha256"] == binding["layout_sha256"]
                and len(read_json(folder / "kv-pages.json")) == binding["restore_anchors"],
                "four reference InputBatch traces or resident KV pages are incomplete")
    size = _numeric_size(work)
    require(size <= LIMITS["numeric_cap_bytes"], "reference raw evidence budget exceeded")
    return dict(status=PASS, independent_BF16_reference="captured_pending_offline_numeric_gate",
                ranks=4, steps=6207, requests=32, predictions=131072, raw_numeric_bytes=size, **FLAGS)


def run(config_path, work):
    config = read_json(config_path)
    validate_config(config)
    source = Path(config["inputs"])
    staged = work / "inputs"
    staged.mkdir()
    for name in sorted(INPUT_NAMES):
        raw = (source / name).read_bytes()
        write_bytes(staged / name, raw)
    replay_inputs(config, work)
    versions = verify_installation(config)
    workload = read_workload(config)
    checkpoint = checkpoint_inventory(config["checkpoint"], workload, verify_shards=True)
    write_json(work / "preflight.json", {
        "versions": versions, "python": sys.version, "python_executable": sys.executable,
        "checkpoint": checkpoint, "all_checkpoint_files_hashed": True,
        "checkpoint_hashes_finished_monotonic_ns": time.monotonic_ns(),
        "config_sha256": digest(config_path), "input_sha256": config["input_sha256"],
    })
    environment = {
        "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1", "VLLM_ENABLE_V1_MULTIPROCESSING":"0",
        "VLLM_USE_V2_MODEL_RUNNER":"1", "VLLM_WORKER_MULTIPROC_METHOD":"spawn",
        "VLLM_USE_FLASHINFER_SAMPLER":"0", "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION":"1",
        "VLLM_KV_CACHE_LAYOUT":"LBHNC", "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS":"20",
        "NCCL_CUMEM_ENABLE":"0", "CUDA_MODULE_LOADING":"EAGER", "PYTHONHASHSEED":"27415",
        "PYTHONFAULTHANDLER":"1",
    }
    argv = [sys.executable, "-B", "-m", "fluxmoe.ref4.ref4_driver", "--config", str(config_path),
            "--work", str(work), "--engine"]
    write_json(work / "reference-launch.json", {"argv": argv, "env_overrides": environment})
    process = subprocess.Popen(argv, env={**os.environ, **environment})
    write_json(work / "reference-started.json", {"pid": process.pid, "started_unix": time.time()})
    code = process.wait()
    write_json(work / "reference-exit.json", {"pid": process.pid, "returncode": code})
    require(code == 0, f"reference child exited with status {code}")
    result = verify_completed(config, work)
    paths = [
        "preflight.json", "control/gpu-before-reference.json", "reference-launch.json",
        "reference-started.json", "reference-exit.json",
        *(f"inputs/{name}" for name in sorted(INPUT_NAMES)),
        *(f"reference/{name}.json" for name in ("replay-result","outputs","fences","worker-exits",
                                               "installed","engine-options","captures")),
        *(f"reference/capture/rank{rank}/{name}" for rank in range(4)
          for name in ("capture.json","kv-pages.json")),
    ]
    write_json(work / "result.json", dict(result, config_sha256=digest(config_path),
                                         evidence={name:digest(work / name) for name in paths}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--engine", action="store_true")
    args = parser.parse_args()
    try:
        if args.engine:
            execute_reference(read_json(args.config), args.work)
        else:
            run(args.config, args.work)
    except BaseException as error:
        write_json(args.work / ("reference-failure.json" if args.engine else "failure.json"),
                   {"error": repr(error), "traceback": traceback.format_exc(), **FLAGS})
        raise


if __name__ == "__main__":
    main()
