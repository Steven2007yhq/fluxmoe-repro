"""Run and retain one static PP1 long method arm before independent reference."""

from __future__ import annotations

import argparse
import ast
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
import traceback

from fluxmoe.tp2pp1.pp1_long_config import ARM, HOST_KV, MAX_LEN, FLAGS

GIB = 1 << 30
BLOCK_SIZE = 16
PAGE_BYTES_PER_RANK = 2**20
MODEL = "mistralai/Mixtral-8x7B-Instruct-v0.1"
REVISION = "eba92302a2861cdc0098cc54bc9f17cb2c47eb61"
WORKLOAD_SHA256 = "a4013c4615a9c8f35383c2bff4d2438d06b6319f6258ce27c9e243a2d4c923a1"
SOURCE_CONTRACT_SHA256 = "74707afe16bfc834cbc679c9885e0c49a636c73db450ee085fc0217d9aa738c5"
# Private vLLM interfaces used by this qualification in addition to the prior
# native KV readback. Fingerprints come from the local 0.29.0 source readback.
REPLAY_SOURCES = {
    "v1/worker/gpu/pp_utils.py": "79cd7d52f7c9fd3bc3f3a3bf61aec3dfe72ec6b4938d1b8b11845a0d75ae0ce4",
    "v1/worker/gpu/input_batch.py": "3929c92e42ae90e4410bb4537dcbdcd171a662e44afc1189a9a3e19037a84410",
    "v1/executor/multiproc_executor.py": "3ed0149a8a8e1550c4f062af40e645d1b734e70f99981bc5bf15f0360507648a",
    "model_executor/models/mixtral.py": "4575826e8258e2ed6c8212558e6dba9e94416a3689275d0b836ea44ea0fff307",
    "model_executor/layers/attention/attention.py": "64a1b218f04a7178d9d41c12fc6ae08f6cff648031bf118216019a48d15572c7",
}
CHECKPOINTS = (1, 512, 1024, 2048, 3072, 4096)
PASS = "PP1_LONG_METHOD_EVIDENCE_PASSED_REFERENCE_PENDING"
ARMS = ("H", "B")
POINT_SHA256 = "e4d0f16f27caf0f2fc218ffd9573a2bfd45bced5658e66afa54dbda9a5a26d97"
SHORT_REUSE_SHA256 = "0611e6079761b3c8b8428cc2326aa23743d2dbb1a607782abf06e08ff6cb30dc"
# 点配置未给 gpu_uuids 时用的卡对（GPU 3/4），按 rank 顺序
GPU_UUIDS = ("GPU-49a16f24-98bf-794a-4ad0-e62d6dff5dec", "GPU-ea48857b-eef3-58d7-2b1d-02dc57f56d46")
LIMITS = dict(owned_rss_cap_bytes=160 * GIB, work_cap_bytes=16 * GIB,
              numeric_cap_bytes=3 * GIB, host_kv_bytes=HOST_KV)
EVIDENCE_FILES = (
    "preflight.json", "request-manifest.json", "vllm-source-contract.json", "method-audit.json",
    "control/gpu-before-method.json", "method-launch.json", "method-started.json", "method-exit.json",
    *(f"method/{name}.json" for name in (
        "arm-result", "outputs", "fences", "installed", "engine-options", "captures", "kv-audit",
        "worker-exits", "admission",
    )),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, value):
    write_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def write_bytes(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _absolute_path(text):
    path = Path(text)
    require(path.is_absolute(), f"expected an absolute path: {text}")
    return path


def _bound_json(path, expected, label):
    content = _absolute_path(path).read_bytes()
    require(hashlib.sha256(content).hexdigest() == expected, f"{label} SHA256 differs")
    return json.loads(content)


def validate_config(config):
    keys = {"schema", "arm", "gpu_uuids", "checkpoint", "inputs", "request_manifest",
            "source_contract", "gpu_blocks", "boot_id", *LIMITS}
    require(set(config) == keys and config["schema"] == 1 and config["arm"] in ARMS,
            "unknown or missing long method configuration")
    require(tuple(config["gpu_uuids"]) == GPU_UUIDS and config["gpu_blocks"] == 4096
            and all(config[key] == value for key, value in LIMITS.items())
            and re.fullmatch(r"[0-9a-f-]{36}", config["boot_id"]),
            "physical GPU pair, frozen budgets or target boot differs")
    inputs = _absolute_path(config["inputs"])
    _absolute_path(config["checkpoint"])
    require(Path(config["request_manifest"]) == inputs / "REQUEST_MANIFEST.json"
            and Path(config["source_contract"]) == inputs / "TARGET_KV_CAPABILITY.json",
            "inputs must come from the same immutable package")


def read_workload(config):
    workload = _bound_json(config["request_manifest"], WORKLOAD_SHA256, "ShareGPT workload")
    requests = workload["requests"]
    require(workload["all_requests_available_initially"] is True
            and len(requests) == workload["request_count"] == 32
            and workload["output_tokens_per_request"] == CHECKPOINTS[-1]
            and workload["total_output_tokens"] == 32 * CHECKPOINTS[-1],
            "expected the frozen 32 × 4096 request manifest")
    for ordinal, request in enumerate(requests):
        tokens = request["prompt_token_ids"]
        require(request["ordinal"] == ordinal and request["request_id"] == f"sharegpt-p32-{ordinal:02d}"
                and len(tokens) == request["prompt_tokens"] and 17 <= len(tokens) <= 138
                and all(type(token) is int and 0 <= token < 32000 for token in tokens)
                and request["output_tokens"] == CHECKPOINTS[-1],
                f"invalid workload row {ordinal}")
    return workload


def check_installation(contract):
    versions = {}
    for name, expected in contract["target_versions"].items():
        actual = metadata.version(name)
        require(actual.split("+")[0] == expected, f"expected {name} {expected}; found {actual}")
        versions[name] = actual
    spec = util.find_spec("vllm")
    require(spec is not None and spec.origin is not None, "vLLM source unavailable")
    root = Path(spec.origin).parent
    for relative, expected in (contract["readback_files"] | REPLAY_SOURCES).items():
        require(digest(root / relative) == expected, f"installed vLLM source differs: {relative}")
    return versions


def checkpoint_inventory(checkpoint, workload, *, verify_shards=False):
    root = Path(checkpoint)
    manifest_path = root / "download_manifest.json"
    record = read_json(manifest_path)
    require(record["repo_id"] == MODEL and record["revision"] == REVISION
            and record["status"] in {"offline_import_verified", "downloaded_verified"},
            "verified offline Mixtral checkpoint required")
    files = record["files"]
    index = read_json(root / "model.safetensors.index.json")["weight_map"]
    shards = {f"model-{i:05d}-of-00019.safetensors" for i in range(1, 20)}
    require(len(index) == 995 and set(index.values()) == shards, "unexpected Mixtral checkpoint index")
    model_config = read_json(root / "config.json")
    geometry = {"model_type": "mixtral", "hidden_size": 4096, "num_hidden_layers": 32,
                "num_attention_heads": 32, "num_key_value_heads": 8,
                "num_local_experts": 8, "vocab_size": 32000}
    require(all(model_config.get(key) == value for key, value in geometry.items()),
            "unexpected Mixtral architecture")
    required_files = shards | {"config.json", "model.safetensors.index.json"}
    for name, expected in workload["tokenizer"]["files"].items():
        require(files[name]["sha256"] == expected, f"tokenizer differs: {name}")
        required_files.add(name)
    if (root / "generation_config.json").exists():
        required_files.add("generation_config.json")
    stats = {}
    for name in sorted(required_files):
        path = root / name
        info = path.stat()
        expected = files[name]
        require(path.is_file() and info.st_size == expected["bytes"]
                and re.fullmatch(r"[0-9a-f]{64}", expected["sha256"]), f"invalid checkpoint file: {name}")
        if verify_shards or name not in shards:
            require(digest(path) == expected["sha256"], f"checkpoint file differs: {name}")
        stats[name] = {"device": info.st_dev, "inode": info.st_ino, "bytes": info.st_size,
                       "mtime_ns": info.st_mtime_ns, "sha256": expected["sha256"]}
    return {"model": MODEL, "revision": REVISION, "manifest_sha256": digest(manifest_path),
            "files": stats}


def _admit_arm_workers(config, work, arm):
    from fluxmoe.tp2pp1.pp1_long_execution import SCHEMA, _query_gpu

    control = work / "control"
    state = read_json(control / "execution.json")
    preflight_path = work / "preflight.json"
    preflight = read_json(preflight_path)
    limits = {key: config[key] for key in LIMITS}
    require(state["schema"] == SCHEMA and state["phase"] == "qualification"
            and state["status"] == "running" and state["work"] == str(work)
            and state["gpu_uuids"] == config["gpu_uuids"] and state["limits"] == limits
            and state["boot_id"] == config["boot_id"],
            "GPU launch requires the registered qualification supervisor")
    require(preflight["all_checkpoint_files_hashed"] is True
            and preflight["config_sha256"] == state["config_sha256"] == digest(work / "config.json"),
            "GPU launch requires the completed model hash receipt")
    binding = dict(
        arm=arm, boot_id=state["boot_id"], attempt_id=state["attempt_id"],
        supervisor=state["supervisor"], qualification=state["worker"],
        hashes_finished_monotonic_ns=preflight["checkpoint_hashes_finished_monotonic_ns"],
        preflight_sha256=digest(preflight_path), config_sha256=state["config_sha256"],
    )
    _query_gpu(control, "before-method", config["gpu_uuids"], limits, launch_binding=binding)


def verify_assets(config, point_sha256=POINT_SHA256):
    inputs = Path(config["inputs"])
    point = _bound_json(str(inputs / "POINT.json"), point_sha256, "long point")
    reuse = _bound_json(str(inputs / "SHORT_REUSE.json"), SHORT_REUSE_SHA256, "short A/B assets")
    require(digest(inputs / f"STATIC_POLICY_{config['arm']}.json") == point["arm_policy_sha256"][config["arm"]],
            "long placement policy differs")
    from fluxmoe.tp2pp1.pp1_cache import CACHE_SHA

    cache = Path(reuse["cache512"]["manifest"])
    require(digest(cache) == CACHE_SHA == point["cache512_sha256"], "cache512 identity differs")
    manifest = read_json(cache)
    require(len(manifest["tensors"]) == 512
            and all(Path(row["filename"]).is_file() and Path(row["filename"]).stat().st_size == row["container_bytes"]
                    for row in manifest["tensors"]), "existing cache512 inventory differs")
    for asset in reuse["native"].values():
        file = Path(asset["path"])
        require(file.stat().st_size == asset["bytes"] and digest(file) == asset["sha256"],
                f"existing native artifact differs: {file}")
    for file in Path(__file__).resolve().parents[1].rglob("*.py"):
        ast.parse(file.read_bytes(), filename=str(file))
    return reuse


def launch_environment(config, work, reuse, point_sha256=POINT_SHA256):
    method = work / "method"
    arm = config["arm"]
    return {
        "CUDA_VISIBLE_DEVICES": ",".join(config["gpu_uuids"]),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_HOME": "/usr/local/cuda",
        "CUDA_MODULE_LOADING": "EAGER",
        "NCCL_CUMEM_ENABLE": "0",
        "NCCL_P2P_LEVEL": "NVL",
        "NCCL_DEBUG": "INFO",
        "NCCL_DEBUG_FILE": str(method / "nccl.%h.%p.log"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "VLLM_USE_SIMPLE_KV_OFFLOAD": "0",
        "VLLM_KV_CACHE_LAYOUT": "LBHNC",
        "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS": "20",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "27415",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "FLUXMOE_ENABLE_TP2PP1_CACHE": "1",
        "FLUXMOE_ENABLE_TP2_PP2_EP2": "0",
        "FLUXMOE_ENABLE_TP2_EP2": "0",
        "FLUXMOE_ENABLE_PAPER_DYNAMIC": "1",
        "FLUXMOE_PAPER_CONTROLLED_TRANSITIONS": "1",
        "FLUXMOE_STATIC_ARM": ARM[arm],
        "FLUXMOE_PP1_LONG_ARM": arm,
        "FLUXMOE_PP1_LONG_WORK": str(work),
        "FLUXMOE_PP1_LONG_POINT": str(Path(config["inputs"]) / "POINT.json"),
        "FLUXMOE_PP1_LONG_POINT_SHA256": point_sha256,
        "FLUXMOE_PAPER_PLANS": str(Path(config["inputs"]) / f"STATIC_POLICY_{arm}.json"),
        "FLUXMOE_PAPER_FULL_CACHE": reuse["cache512"]["manifest"],
        "FLUXMOE_CPU_CODEC_LIBRARY": reuse["native"]["cpu"]["path"],
        "FLUXMOE_CUDA_LIBRARY": reuse["native"]["k1"]["path"],
        "FLUXMOE_MIXED_VMM_LIBRARY": reuse["native"]["vmm"]["path"],
        "FLUXMOE_PHASE_JOURNAL_DIR": str(method / "worker-phases"),
        "FLUXMOE_PAPER_SIGNAL_DIR": str(method / "paper-signals"),
        "FLUXMOE_PP1_LONG_KV_WITNESS": str(method / "kv"),
        "FLUXMOE_PP1_LONG_KV_RECEIPTS": str(method / "host-pool"),
    }


def engine_options(config, directory):
    from fluxmoe.ep2_validation import engine_config
    from fluxmoe.tp2pp1.pp1_long_runtime_config import method_kv_transfer_options

    point = read_json(Path(config["inputs"]) / "POINT.json")
    gpu_kv = point["GPU_KV"]["bytes_per_rank"]
    options = engine_config(32, MAX_LEN, gpu_kv)
    options["max_num_batched_tokens"] = point["configuration"]["max_num_batched_tokens"]
    options["compilation_config"]["pass_config"] = {"enable_sp": False}
    return dict(
        options, model=config["checkpoint"], tokenizer=config["checkpoint"],
        load_format="fluxmoe_tp2ep2_paper_cached_long", trust_remote_code=False,
        model_loader_extra_config=dict(experimental_tp2pp1_cache=True, confirm_CTA128=True, max_trace_events=0),
        num_gpu_blocks_override=gpu_kv // PAGE_BYTES_PER_RANK, kv_offloading_backend="native",
        kv_transfer_config=method_kv_transfer_options(directory), shutdown_timeout=20,
    )


def _bootstrap():
    from fluxmoe.tp2pp1.pp1_contract import external_environment_state, validate_start_environment
    from fluxmoe.paper_signals import ensure_install
    from fluxmoe.tp2pp1.pp1_long_loader import register_pp1_long_cached_loader

    validate_start_environment()
    external_environment_state()
    ensure_install()
    register_pp1_long_cached_loader()


def _close_engine(engine, directory):
    workers = [handle.proc for handle in engine.model_executor.workers]
    try:
        engine.engine_core.shutdown()
    finally:
        for worker in workers:
            worker.join(timeout=5)
        exits = [{"pid": worker.pid, "exitcode": worker.exitcode} for worker in workers]
        write_json(directory / "worker-exits.json", exits)
    require(len(exits) == 2 and all(row["exitcode"] == 0 for row in exits),
            "original parent did not record two clean GPU worker exits")


def run_engine(config, work):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.core_client import InprocClient
    from fluxmoe.tp2pp1 import pp1_long_capture as capture
    from fluxmoe.tp2pp1.pp1_long_batch import SAMPLING, run_frozen_batch
    from fluxmoe.tp2pp1 import pp1_long_worker as worker
    from fluxmoe.tp2pp1.pp1_long_witness import audit_witness

    directory = work / "method"
    workload = read_workload(config)
    require(checkpoint_inventory(config["checkpoint"], workload) == read_json(work / "preflight.json")["checkpoint"],
            "checkpoint metadata changed after full-file verification")
    options = engine_options(config, directory / "kv")
    write_json(directory / "engine-options.json", options)
    llm = None
    try:
        _admit_arm_workers(config, work, config["arm"])
        llm = LLM(**options)
        engine = llm.llm_engine
        require(isinstance(engine.engine_core, InprocClient), "registered frontend must own the engine and rank children")
        core = engine.engine_core.engine_core
        require(not core.async_scheduling and not core.batch_queue, "long method requires serial native scheduler steps")
        installed = llm.collective_rpc(worker.install_static)
        write_json(directory / "installed.json", installed)

        def register(rows):
            bound = [dict(request_id=row["internal_id"],
                          prompt_token_ids=workload["requests"][row["ordinal"]]["prompt_token_ids"]) for row in rows]
            capture_rows = llm.collective_rpc(capture.install, args=(
                str(directory / "capture"), bound, CHECKPOINTS, CHECKPOINTS[-1]))
            write_json(directory / "admission.json", {"requests": rows, "capture_install": capture_rows})

        def commit(row):
            write_json(directory / f"request-{row['ordinal']:02d}.json", row)

        def resources():
            # The outer supervisor continuously samples RSS and work bytes.
            require(Path("/proc/sys/kernel/random/boot_id").read_text().strip() == config["boot_id"],
                    "boot changed while running long method")

        sampling = SamplingParams(**SAMPLING, seed=27415, detokenize=False,
                                  output_kind=RequestOutputKind.DELTA)
        results = run_frozen_batch(engine, core, sampling, config["request_manifest"], WORKLOAD_SHA256,
                                   f"{work.name}.{config['arm']}", register, commit, resources)
        write_json(directory / "outputs.json", results)
        drain_steps = 0
        while core.scheduler.has_requests():
            require(drain_steps < 128, "native scheduler or connector failed to drain")
            engine.step()
            drain_steps += 1
        fences = llm.collective_rpc(capture.fence)
        capture.validate_fences(fences, config["gpu_uuids"], initial=installed)
        write_json(directory / "fences.json", fences)
        captures = llm.collective_rpc(worker.finish_method)
        write_json(directory / "captures.json", captures)
        write_json(directory / "kv-audit.json", audit_witness(directory / "kv"))
    finally:
        if llm is not None:
            original = sys.exception()
            try:
                _close_engine(llm.llm_engine, directory)
            except Exception as cleanup:
                if original is None:
                    raise
                original.add_note(f"engine teardown also failed: {cleanup!r}")
    write_json(directory / "arm-result.json", {
        "status": "arm_completed", "arm": config["arm"], "requests": len(results["requests"]),
        "output_tokens": results["successful_output_tokens"], "drain_steps": drain_steps,
    })


def audit_method(work, config):
    from fluxmoe.tp2pp1 import pp1_long_capture as capture
    from fluxmoe.tp2pp1 import pp1_long_witness as witness
    from fluxmoe.tp2pp1.pp1_long_execution import _numeric_size

    directory = work / "method"
    preflight = read_json(work / "preflight.json")
    state = read_json(work / "control" / "execution.json")
    gate = read_json(work / "control" / "gpu-before-method.json")
    binding = gate["launch_binding"]
    require(gate["admission_passed"] is True and gate["registered_processes_match"] is True
            and gate["gpu_uuids"] == config["gpu_uuids"] and gate["gpu_memory_admissible"] is True
            and gate["selected_compute_rows"] == []
            and binding["arm"] == config["arm"] and gate["observed_boot_id"] == state["boot_id"] == config["boot_id"]
            and binding["attempt_id"] == state["attempt_id"] and binding["supervisor"] == state["supervisor"]
            and binding["qualification"] == state["worker"]
            and binding["config_sha256"] == preflight["config_sha256"] == digest(work / "config.json")
            and binding["preflight_sha256"] == digest(work / "preflight.json")
            and 0 < preflight["checkpoint_hashes_finished_monotonic_ns"]
            == binding["hashes_finished_monotonic_ns"] <= gate["started_monotonic_ns"],
            "post-hash admission does not bind the actual method attempt")
    arm_result = read_json(directory / "arm-result.json")
    require(arm_result["status"] == "arm_completed" and arm_result["arm"] == config["arm"]
            and (arm_result["requests"], arm_result["output_tokens"]) == (32, 131072),
            "long method did not complete the frozen workload")
    fences = capture.validate_fences(read_json(directory / "fences.json"), config["gpu_uuids"],
                                     initial=read_json(directory / "installed.json"))
    pids = {row["pid"] for row in fences}
    exits = read_json(directory / "worker-exits.json")
    require(len(exits) == 2 and {row["pid"] for row in exits} == pids
            and all(row["exitcode"] == 0 for row in exits)
            and read_json(work / "method-exit.json")["returncode"] == 0,
            "original parent exit coverage differs")
    pools = [read_json(path) for path in sorted((directory / "host-pool").glob("host-kv-*.json"))]
    require(len(pools) == 2 and {row["pid"] for row in pools} == pids
            and all(row["bytes"] == HOST_KV // 2 and row["shared_mmap"] is False for row in pools),
            "private host pool allocation differs from the original workers")
    captured = read_json(directory / "captures.json")
    require(len(captured) == 2 and {row["pid"] for row in captured} == pids
            and all(row["controller_closed"] is True for row in captured), "static worker teardown differs")
    proof = witness.audit_witness(directory / "kv")
    require(proof == read_json(directory / "kv-audit.json") and {row["pid"] for row in proof["pools"]} == pids
            and [row["uuid"] for row in proof["pools"]] == config["gpu_uuids"],
            "raw witness differs from the recorded pools and workers")
    workload = _bound_json(str(work / "request-manifest.json"), WORKLOAD_SHA256, "recovered request manifest")
    output = read_json(directory / "outputs.json")
    registered = read_json(directory / "admission.json")["requests"]
    require(len(output["requests"]) == len(registered) == 32
            and output["successful_output_tokens"] == 131072 and output["manifest_sha256"] == WORKLOAD_SHA256,
            "invalid complete method token history")
    requests, histories, salts = [], {}, {}
    for frozen, row, admission in zip(workload["requests"], output["requests"], registered, strict=True):
        i = frozen["ordinal"]
        prompt = frozen["prompt_token_ids"]
        require(row == read_json(directory / f"request-{i:02d}.json")
                and all(row[field] == value for field, value in admission.items())
                and i == row["ordinal"] and row["prompt_sha256"] == frozen["prompt_sha256"]
                and len(row["token_ids"]) == CHECKPOINTS[-1]
                and all(type(token) is int and 0 <= token < 32000 for token in row["token_ids"]),
                f"frozen prompt or generated token history differs at request {i}")
        rid = row["internal_id"]
        requests.append(dict(request_id=rid, prompt_token_ids=prompt))
        histories[rid] = row["token_ids"]
        salts[rid] = hashlib.sha256(row["cache_salt"].encode()).hexdigest()
    scheduler_rows = witness._read_journal(directory / "kv", "scheduler")
    require({row["request_id"]: row["salt_sha256"] for row in scheduler_rows if row["event"] == "request"} == salts,
            "scheduler admission does not match frozen request salts")
    prompts = {row["request_id"]: row["prompt_token_ids"] for row in requests}
    for block in proof["witnesses"]:
        rid = block["request_id"]
        begin = block["logical_block"] * witness.BLOCK_SIZE
        tokens = (prompts[rid] + histories[rid])[begin:begin + witness.BLOCK_SIZE]
        require(len(tokens) == witness.BLOCK_SIZE and block["prompt_tokens"] == len(prompts[rid])
                and block["salt_sha256"] == salts[rid]
                and block["token_sha256"] == hashlib.sha256(struct.pack("<16i", *tokens)).hexdigest(),
                "witnessed page differs from the real request history")
    numeric = capture.audit_method(directory / "capture", requests, histories, CHECKPOINTS,
                                   CHECKPOINTS[-1], proof["anchors"], fences)
    size = _numeric_size(work)
    require(size <= LIMITS["numeric_cap_bytes"], "method numeric evidence cap exceeded")
    return dict(status=PASS, arm=config["arm"], requests=32, output_tokens=131072, owned_rank_fences=2,
                witnessed_restores=len(proof["witnesses"]), numeric_capture=numeric, evidence_bytes=size,
                independent_BF16_reference="pending", **FLAGS)


def run(config_path, work):
    config = read_json(config_path)
    validate_config(config)
    workload = read_workload(config)
    contract = _bound_json(config["source_contract"], SOURCE_CONTRACT_SHA256, "vLLM source contract")
    versions = check_installation(contract)
    reuse = verify_assets(config)
    checkpoint = checkpoint_inventory(config["checkpoint"], workload, verify_shards=True)
    write_json(work / "preflight.json", {
        "versions": versions, "python": sys.version, "python_executable": sys.executable,
        "checkpoint": checkpoint, "all_checkpoint_files_hashed": True,
        "checkpoint_hashes_finished_monotonic_ns": time.monotonic_ns(),
        "request_manifest_sha256": WORKLOAD_SHA256, "source_contract_sha256": SOURCE_CONTRACT_SHA256,
        "config_sha256": digest(config_path), "short_asset_reuse_sha256": SHORT_REUSE_SHA256,
        "point_sha256": POINT_SHA256,
    })
    for field, name, expected in (
        ("request_manifest", "request-manifest.json", WORKLOAD_SHA256),
        ("source_contract", "vllm-source-contract.json", SOURCE_CONTRACT_SHA256),
    ):
        data = Path(config[field]).read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, f"{field} changed after preflight")
        write_bytes(work / name, data)
    directory = work / "method"
    directory.mkdir()
    for name in ("capture", "kv", "host-pool", "paper-signals", "worker-phases"):
        (directory / name).mkdir()
    environment = launch_environment(config, work, reuse)
    argv = [sys.executable, "-B", "-m", "fluxmoe.tp2pp1.pp1_long_driver", "--config", str(config_path),
            "--work", str(work), "--engine"]
    write_json(work / "method-launch.json", {"argv": argv, "env_overrides": environment})
    process = subprocess.Popen(argv, env={**os.environ, **environment})
    write_json(work / "method-started.json", {"pid": process.pid, "started_unix": time.time()})
    code = process.wait()
    write_json(work / "method-exit.json", {"pid": process.pid, "returncode": code})
    require(code == 0, f"long method engine exited with status {code}")
    audit = audit_method(work, config)
    write_json(work / "method-audit.json", audit)
    write_json(work / "result.json", dict(audit, config_sha256=digest(config_path),
                                         evidence={name: digest(work / name) for name in EVIDENCE_FILES}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--engine", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve(strict=True)
    config_path = args.config.resolve(strict=True)
    try:
        if args.engine:
            config = read_json(config_path)
            validate_config(config)
            require(os.environ["FLUXMOE_PP1_LONG_WORK"] == str(work), "engine scope differs")
            run_engine(config, work)
        else:
            run(config_path, work)
    except BaseException as error:
        write_json(work / ("method-failure.json" if args.engine else "failure.json"),
                   {"status": "failed", "error": repr(error), "traceback": traceback.format_exc()})
        raise


if __name__ in ("__main__", "__mp_main__") and "FLUXMOE_PP1_LONG_WORK" in os.environ:
    _bootstrap()
if __name__ == "__main__":
    main()


