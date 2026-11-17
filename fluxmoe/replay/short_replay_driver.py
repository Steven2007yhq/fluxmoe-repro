"""Execute the fenced step 0–396 replay on B or the resident BF16 reference."""

import argparse
import ast
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

from fluxmoe.tp2pp1 import pp1_long_driver as b_driver
from fluxmoe.ref4 import ref4_driver as resident_driver
from fluxmoe.ref4.ref4_sampling import build_sampling
from fluxmoe.replay.short_replay_protocol import (
    FLAGS, INPUT_HASHES, INPUT_TOKENS, PREDICTIONS, REQUESTS, ROLES, STEPS, VOCAB,
    digest, host_snapshot, load, need, origin, own_marker, own_work, read_inputs,
    reference_drain, runtime, verify_origin, verify_target_source,
)
from fluxmoe.replay.short_sampler import policy_from, verify_checkpoint, verify_installed_sampler


def role_driver(role):
    return b_driver if role == "B" else resident_driver


def validate_config(role, config):
    role_driver(role).validate_config(config)


def bind_config(role, boot, output):
    target = Path(runtime()["target_package"])
    name = "CONFIG_B.json" if role == "B" else "CONFIG_REFERENCE.json"
    need(Path.cwd() == target and output == own_marker(role) / "bound-config.json",
         "short replay runtime or config path differs")
    config = load(target / name)
    host = host_snapshot()
    need(config["boot_id"] is None and host["node"] == runtime()["target_node"]
         and host["boot_id"] == boot and not output.exists() and not output.is_symlink(),
         "live host, admitted boot or new config path differs")
    config["boot_id"] = boot
    validate_config(role, config)
    b_driver.write_json(output, config)


def drive_b_prefix(engine, core, requests, sampling, layout, histories, namespace, register, check_resources):
    from fluxmoe.tp2pp1.pp1_long_batch import SAMPLING, _abort_owned, _admit

    need(re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", namespace) is not None
         and all(getattr(sampling, key) == value for key, value in SAMPLING.items())
         and sampling.output_kind.name == "DELTA" and not sampling.trace_decode_token_ids,
         "B sampler or request namespace differs")
    admissions, _arrival, _release = _admit(engine, core, requests, sampling, namespace, register)
    processor = engine.output_processor
    canonical = {row["external_id"]: requests[row["ordinal"]]["request_id"] for row in admissions}
    outputs = {r["request_id"]: [] for r in requests}
    try:
        for frame in layout:
            step = frame["step"]
            check_resources()
            expected = {row["request_id"]: row["end"] for row in frame["rows"] if row["end"] >= row["prefill_len"]}
            seen = set()
            for output in engine.step():
                key = canonical.get(output.request_id)
                # 全长回放中每个请求在第 4096 个输出处以 length 正常结束
                final = key in expected and expected[key] == len(histories[key]) - 1
                need(key is not None and output.finished is final,
                     f"unexpected or finished B request at step {step}")
                if not output.outputs:
                    continue
                single, = output.outputs
                values = list(single.token_ids)
                if not values:
                    continue
                need(key in expected and key not in seen and single.index == 0
                     and single.finish_reason == ("length" if final else None) and single.stop_reason is None
                     and len(values) == 1
                     and type(values[0]) is int and 0 <= values[0] < VOCAB,
                     f"invalid B greedy result at step {step} for {key}")
                outputs[key].append(values[0])
                seen.add(key)
            need(seen == set(expected), f"B greedy row coverage differs at step {step}")
        drain_steps = 0
        while core.scheduler.has_requests():
            need(drain_steps < 128, "native B scheduler or connector did not drain")
            check_resources()
            need(not engine.step(), "diagnostic cutoff produced an unexpected client output")
            drain_steps += 1
        need(not processor.request_states and not engine.has_unfinished_requests()
             and sum(map(len, outputs.values())) == PREDICTIONS,
             "full B workload did not finish with the frozen trace")
        return outputs, drain_steps
    except BaseException as error:
        _abort_owned(engine, processor, set(canonical), error)
        raise


def run_b(config, work, inputs, layout, requests, histories):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.core_client import InprocClient

    from fluxmoe.tp2pp1 import pp1_long_capture as base_capture
    from fluxmoe.tp2pp1.pp1_long_batch import SAMPLING
    from fluxmoe.tp2pp1 import pp1_long_worker as workers
    from fluxmoe.replay import short_replay_capture as capture

    directory = work / "method"
    options = b_driver.engine_options(config, directory / "kv")
    b_driver.write_json(directory / "engine-options.json", options)
    llm = None
    try:
        b_driver._admit_arm_workers(config, work, config["arm"])
        llm = LLM(**options)
        engine = llm.llm_engine
        need(isinstance(engine.engine_core, InprocClient), "B GPU workers must have their original frontend parent")
        core = engine.engine_core.engine_core
        need(not core.async_scheduling and not core.batch_queue, "B replay requires the native serial scheduler")
        installed = llm.collective_rpc(workers.install_static)
        b_driver.write_json(directory / "installed.json", installed)

        def register(admissions):
            id_map = {row["internal_id"]: requests[row["ordinal"]]["request_id"] for row in admissions}
            capture_install = llm.collective_rpc(capture.install_b, args=(
                str(directory / "capture"), str(inputs), id_map,
            ))
            b_driver.write_json(directory / "admission.json", dict(requests=admissions, capture_install=capture_install))

        def check_resources():
            need(Path("/proc/sys/kernel/random/boot_id").read_text().strip() == config["boot_id"],
                 "boot changed during B prefix")

        sampling = SamplingParams(**SAMPLING, seed=27415, detokenize=False,
                                  output_kind=RequestOutputKind.DELTA)
        policy = policy_from(inputs)
        need(engine.renderer.get_eos_token_id() == policy["renderer_eos_token_id"],
             "B renderer EOS differs from the verified policy")
        b_driver.write_json(directory / "sampler-policy.json", policy)
        original_namespace = origin(inputs)["origins"][config["arm"]]["namespace"]
        outputs, drain_steps = drive_b_prefix(
            engine, core, requests, sampling, layout, histories, original_namespace, register, check_resources,
        )
        b_driver.write_json(directory / "outputs.json", outputs)
        fences = llm.collective_rpc(capture.fence_b)
        base_capture.validate_fences(fences, config["gpu_uuids"], initial=installed)
        b_driver.write_json(directory / "fences.json", fences)
        b_driver.write_json(directory / "captures.json", llm.collective_rpc(workers.finish_method))
    finally:
        if llm is not None:
            original = sys.exception()
            try:
                b_driver._close_engine(llm.llm_engine, directory)
            except Exception as cleanup:
                if original is None:
                    raise
                original.add_note(f"B original-parent teardown failed: {cleanup!r}")
    b_driver.write_json(directory / "short-result.json", dict(
        status="prefix_completed", steps=STEPS, requests=REQUESTS, input_tokens=INPUT_TOKENS,
        predictions=PREDICTIONS, explicit_drain_requests=0, drain_steps=drain_steps,
    ))


def drive_reference_prefix(executor, schedule, layout):
    for frame in layout:
        need(executor.execute_model(schedule.make(frame)) is None, "resident executor did not enter native sampling")
        schedule.observe(frame, executor.sample_tokens(None))
    drain = reference_drain(schedule, layout)
    need(executor.execute_model(drain) is not None, "resident executor did not drain original requests")
    return schedule.predicted


def run_reference(config, work, inputs, layout, requests, histories):
    from vllm import LLM, SamplingParams
    from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
    from vllm.v1.engine.core_client import InprocClient

    from fluxmoe.ref4.ref4_capture import finish
    from fluxmoe.ref4.ref4_capture_base import validate_fences
    from fluxmoe.ref4.ref4_schedule import ReplaySchedule
    from fluxmoe.replay import short_replay_capture as capture

    directory = work / "reference"
    options = resident_driver.engine_options(config, inputs)
    b_driver.write_json(directory / "engine-options.json", options)
    llm = None
    try:
        resident_driver.admit_workers(config, work)
        llm = LLM(**options)
        engine = llm.llm_engine
        need(isinstance(engine.engine_core, InprocClient), "resident GPU workers must have their original parent")
        core = engine.engine_core.engine_core
        need(not core.async_scheduling and not core.batch_queue and not core.scheduler.has_requests(),
             "resident replay requires an idle serial executor")
        sampling, policy = build_sampling(SamplingParams, engine.renderer, Path(config["checkpoint"]), origin(inputs))
        b_driver.write_json(directory / "sampler-policy.json", policy)
        schedule = ReplaySchedule(requests, histories, sampling, NewRequestData, CachedRequestData, SchedulerOutput)
        need(sum(map(len, schedule.blocks.values())) == 8305, "native resident block assignment differs")
        installed = llm.collective_rpc(capture.install_reference, args=(
            str(directory / "capture"), str(inputs), {r["request_id"]: r["request_id"] for r in requests},
        ))
        b_driver.write_json(directory / "installed.json", installed)
        outputs = drive_reference_prefix(engine.model_executor, schedule, layout)
        b_driver.write_json(directory / "outputs.json", outputs)
        fences = llm.collective_rpc(capture.fence_reference)
        validate_fences(fences, config["gpu_uuids"], initial=installed)
        b_driver.write_json(directory / "fences.json", fences)
        b_driver.write_json(directory / "captures.json", llm.collective_rpc(finish))
    finally:
        if llm is not None:
            original = sys.exception()
            try:
                resident_driver.close_engine(llm.llm_engine, directory)
            except Exception as cleanup:
                if original is None:
                    raise
                original.add_note(f"resident original-parent teardown failed: {cleanup!r}")
    b_driver.write_json(directory / "short-result.json", dict(
        status="prefix_completed", steps=STEPS, requests=REQUESTS, input_tokens=INPUT_TOKENS,
        predictions=PREDICTIONS, explicit_drain_requests=REQUESTS, drain_steps=1,
    ))


def completed_b_receipt(b_work, marker, host):
    from fluxmoe.tp2pp1.pp1_long_execution import _read_pass_result
    from fluxmoe.replay.short_replay_audit import validate_marker, validate_terminal

    state = load(b_work / "control/execution.json")
    config = load(b_work / "config.json")
    original_host = load(b_work / "preflight.json")["host"]
    same_boot = original_host["boot_id"] == host["boot_id"]
    need(state["work"] == str(own_work("B")) and state["boot_id"] == config["boot_id"] == original_host["boot_id"]
         and original_host["node"] == host["node"] == runtime()["target_node"]
         and original_host["boot_started_unix"] <= state["started_unix"] <= state["finished_unix"]
         and (original_host == host if same_boot else state["finished_unix"] < host["boot_started_unix"]),
         "paired B original boot, host or chronology differs")
    result_sha = _read_pass_result(b_work, digest(b_work / "config.json"))
    validate_terminal(b_work, "B", config, state)
    marker_hashes = validate_marker(marker, b_work, state)
    need(state["result_sha256"] == result_sha, "paired B supervisor result hash differs")
    return dict(work=state["work"], attempt_id=state["attempt_id"], boot_id=state["boot_id"],
                result_sha256=result_sha, started_unix=state["started_unix"], finished_unix=state["finished_unix"],
                reference_host=host, same_boot=same_boot, marker_sha256=marker_hashes, group_closed=True, **FLAGS)


def require_completed_b(work, host):
    from fluxmoe.tp2pp1.pp1_long_execution import _group_members, _live_owner

    need(work == own_work("reference"), "reference work path differs from the paired B scope")
    b_work = own_work("B")
    pairing = completed_b_receipt(b_work, own_marker("B"), host)
    state = load(b_work / "control/execution.json")
    need(not _live_owner(state["supervisor"], state["boot_id"])
         and not _group_members(state["worker"], state["boot_id"]),
         "paired B original registered process or group is still live")
    return pairing, load(b_work / "preflight.json")["checkpoint"]


def launch_environment(role, config, work, reuse):
    if role == "B":
        return b_driver.launch_environment(config, work, reuse)
    return {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": "1",
        "VLLM_KV_CACHE_LAYOUT": "LBHNC", "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS": "20",
        "NCCL_CUMEM_ENABLE": "0", "CUDA_MODULE_LOADING": "EAGER", "PYTHONHASHSEED": "27415",
        "PYTHONFAULTHANDLER": "1",
    }


def run(role, config_path, work):
    import numpy

    from fluxmoe.replay.short_replay_audit import validate_run

    config = load(config_path)
    validate_config(role, config)
    host = host_snapshot()
    need(work == own_work(role) and host["node"] == runtime()["target_node"]
         and host["boot_id"] == config["boot_id"], "live host, boot or one-shot work path differs")
    source = Path(config["inputs"])
    layout, _requests, _histories = read_inputs(source)
    verify_origin(source, layout)
    inputs = work / "short-inputs"
    inputs.mkdir()
    for name in INPUT_HASHES:
        b_driver.write_bytes(inputs / name, (source / name).read_bytes())
    read_inputs(inputs)
    workload = b_driver.read_workload(config)
    verify_target_source(inputs)
    sampler_sources = verify_installed_sampler(inputs)
    for path in Path(__file__).resolve().parents[1].rglob("*.py"):
        ast.parse(path.read_bytes(), filename=str(path))
    reuse, predecessor = None, None
    if role == "B":
        contract = b_driver._bound_json(config["source_contract"], b_driver.SOURCE_CONTRACT_SHA256, "vLLM source contract")
        versions = b_driver.check_installation(contract)
        reuse = b_driver.verify_assets(config)
    else:
        need(all(digest(source / name) == sha for name, sha in config["input_sha256"].items()),
             "reference lineage input hashes differ")
        versions = resident_driver.verify_installation(config)
        predecessor, b_checkpoint = require_completed_b(work, host)
        b_driver.write_json(work / "paired-B.json", predecessor)
    checkpoint = b_driver.checkpoint_inventory(config["checkpoint"], workload, verify_shards=True)
    verify_checkpoint(inputs, checkpoint)
    if role == "reference":
        verify_checkpoint(inputs, b_checkpoint)
        if predecessor["same_boot"]:
            need(checkpoint == b_checkpoint, "same-boot checkpoint file identities differ from completed B")
    b_driver.write_json(work / "preflight.json", dict(
        versions=versions, numpy=numpy.__version__, python=sys.version, python_executable=sys.executable,
        checkpoint=checkpoint, all_checkpoint_files_hashed=True,
        checkpoint_hashes_finished_monotonic_ns=time.monotonic_ns(),
        config_sha256=digest(config_path), input_sha256=INPUT_HASHES,
        short_replay_role=role, paired_b=predecessor, host=host, target_sampler_sha256=sampler_sources, **FLAGS,
    ))
    directory_name = ROLES[role][0]
    directory = work / directory_name
    directory.mkdir()
    (directory / "capture").mkdir()
    if role == "B":
        for name in ("kv", "host-pool", "paper-signals", "worker-phases"):
            (directory / name).mkdir()
    environment = launch_environment(role, config, work, reuse)
    argv = [sys.executable, "-B", "-m", "fluxmoe.replay.short_replay_driver", "--config", str(config_path),
            "--work", str(work), "--role", role, "--engine"]
    b_driver.write_json(work / f"{directory_name}-launch.json", dict(argv=argv, env_overrides=environment))
    child = subprocess.Popen(argv, env={**os.environ, **environment})
    b_driver.write_json(work / f"{directory_name}-started.json", dict(pid=child.pid, started_unix=time.time()))
    code = child.wait()
    b_driver.write_json(work / f"{directory_name}-exit.json", dict(pid=child.pid, returncode=code))
    need(code == 0, f"{role} diagnostic engine exited with status {code}")
    audit, paths = validate_run(work, role, config)
    b_driver.write_json(work / "short-audit.json", audit)
    b_driver.write_json(work / "result.json", dict(
        audit, config_sha256=digest(config_path),
        evidence={str(path.relative_to(work)): digest(path) for path in [*paths, work / "short-audit.json"]},
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=ROLES, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--bind-config", type=Path)
    parser.add_argument("--admitted-boot")
    parser.add_argument("--engine", action="store_true")
    args = parser.parse_args()
    if args.bind_config is not None:
        need(args.config is args.work is None and not args.engine and args.admitted_boot,
             "bind-config requires exactly one admitted boot and role")
        bind_config(args.role, args.admitted_boot, args.bind_config)
        return
    need(args.config and args.work and args.admitted_boot is None, "short replay requires a frozen config and work")
    config_path, work = args.config.resolve(strict=True), args.work.resolve(strict=True)
    try:
        if not args.engine:
            run(args.role, config_path, work)
            return
        config = load(config_path)
        validate_config(args.role, config)
        inputs = work / "short-inputs"
        layout, requests, histories = read_inputs(inputs)
        workload = b_driver.read_workload(config)
        need(b_driver.checkpoint_inventory(config["checkpoint"], workload) == load(work / "preflight.json")["checkpoint"],
             "checkpoint inventory changed after full verification")
        if args.role == "B":
            need(os.environ.get("FLUXMOE_PP1_LONG_WORK") == str(work), "B child scope differs")
            run_b(config, work, inputs, layout, requests, histories)
        else:
            run_reference(config, work, inputs, layout, requests, histories)
    except BaseException as error:
        b_driver.write_json(work / ("short-engine-failure.json" if args.engine else "failure.json"),
                            dict(status="failed", role=args.role, error=repr(error),
                                 traceback=traceback.format_exc(), **FLAGS))
        raise


if __name__ in ("__main__", "__mp_main__") and "FLUXMOE_PP1_LONG_WORK" in os.environ:
    b_driver._bootstrap()
if __name__ == "__main__":
    main()
