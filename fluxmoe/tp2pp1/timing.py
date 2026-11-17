"""两卡 TP2/PP1/EP2 的 H/B 计时入口：首点 32 条 ShareGPT 请求 × 4096 输出，关闭全部诊断。

加载、静态放置、KV 预算与引擎参数与 H22/H28 的长负载相同；KV 换出用原生 OffloadingConnector 加同一私有
host 池，不装数值采集、KV 见证、调度器信号与每步日志。保留的测量：
- 图 5：前端按主机单调时钟记录共同放行时刻与每个请求的首 token、末 token、完成时刻；
- 图 6(b)：每个 rank 在每次根 forward 前后各记一个 CUDA event（不同步，结束 fence 后再读），
  前端按调度结果记录每步调度的请求数与其中的解码请求数。
每次运行先用同一批 prompt（另一组请求 ID 与 cache_salt）各生成 32 token 预热，排空并双 rank fence 后再放行计时请求。
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

WARMUP_TOKENS = 32


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def timing_install(worker):
    """在根 forward 前后登记 CUDA event；排在静态控制器的钩子之后，覆盖整次分页前向。"""
    import torch
    from vllm.distributed import get_tp_group

    model = worker.model_runner.model
    state = dict(active=False, events=[])

    def before(module, args, kwargs):
        if state["active"]:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            state["events"].append([event, None])

    def after(module, args, kwargs, output):
        if state["active"]:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            state["events"][-1][1] = event

    handles = [model.register_forward_pre_hook(before, with_kwargs=True),
               model.register_forward_hook(after, with_kwargs=True, always_call=True)]
    worker._timing = dict(state=state, handles=handles, rank=get_tp_group().rank_in_group)
    return dict(rank=worker._timing["rank"], device=torch.cuda.current_device())


def timing_begin(worker):
    import torch
    torch.cuda.synchronize()
    timing = worker._timing
    timing["state"].update(active=True, events=[])
    timing["counters"] = dict(worker.model_runner.model._fluxmoe_controller.pager.counters)
    return timing["rank"]


def timing_end(worker):
    import torch
    torch.cuda.synchronize()
    timing = worker._timing
    state = timing["state"]
    state["active"] = False
    pager = worker.model_runner.model._fluxmoe_controller.pager
    counters = {key: value - timing["counters"][key] for key, value in pager.counters.items()}
    forward_ms = [start.elapsed_time(end) for start, end in state["events"]]
    return dict(rank=timing["rank"], forward_ms=forward_ms, pager_counters=counters,
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())


def record_steps(scheduler, rows):
    """包住调度器：每个非空步记下调度的请求数、token 数和其中的解码请求数（已有输出且本步只算 1 个 token）。"""
    original = scheduler.schedule

    def schedule(*args, **kwargs):
        output = original(*args, **kwargs)
        if output.total_num_scheduled_tokens:
            decode = sum(1 for request_id, count in output.num_scheduled_tokens.items()
                         if count == 1 and scheduler.requests[request_id].num_output_tokens > 0)
            rows.append(dict(scheduled_ns=time.monotonic_ns(), requests=len(output.num_scheduled_tokens),
                             tokens=output.total_num_scheduled_tokens, decode_requests=decode))
        return output

    scheduler.schedule = schedule
    return lambda: delattr(scheduler, "schedule")


def summarize(results, steps, ranks, fenced_ns):
    released = results["service_start_monotonic_ns"]
    requests = results["requests"]
    tokens = sum(len(row["token_ids"]) for row in requests)
    ttft = [(row["first_token_ns"] - released) / 1e6 for row in requests]
    tpot = [(row["last_token_ns"] - row["first_token_ns"]) / 1e6 / (len(row["token_ids"]) - 1) for row in requests]
    forward = [max(values) for values in zip(*(rank["forward_ms"] for rank in ranks))]
    decode = [i for i, row in enumerate(steps) if row["decode_requests"] == row["requests"]]
    return dict(
        output_tokens=tokens,
        throughput_tokens_per_s=tokens / ((results["last_request_completion_monotonic_ns"] - released) / 1e9),
        service_seconds=(results["last_request_completion_monotonic_ns"] - released) / 1e9,
        fenced_seconds=(fenced_ns - released) / 1e9,
        mean_ttft_ms=sum(ttft) / len(ttft),
        mean_tpot_ms=sum(tpot) / len(tpot),
        steps=len(steps), pure_decode_steps=len(decode),
        mean_decode_forward_ms=sum(forward[i] for i in decode) / len(decode),
        mean_decode_active_batch=sum(steps[i]["requests"] for i in decode) / len(decode),
    )


def run_engine(arm, inputs, output, run_id):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from fluxmoe.tp2pp1 import pp1_long_driver as driver
    from fluxmoe.tp2pp1 import pp1_long_worker as worker
    from fluxmoe.tp2pp1.pp1_long_batch import SAMPLING, run_frozen_batch
    from fluxmoe.tp2pp1.pp1_long_runtime_config import timing_kv_transfer_options

    config = json.loads((output / "config.json").read_text())
    workload = driver.read_workload(config)
    options = driver.engine_options(config, output)
    options["kv_transfer_config"] = timing_kv_transfer_options()
    write_json(output / "engine-options.json", options)
    started = time.monotonic_ns()
    llm = LLM(**options)
    try:
        engine = llm.llm_engine
        core = engine.engine_core.engine_core
        driver.require(not core.async_scheduling and not core.batch_queue, "serial native scheduler steps required")
        installed = llm.collective_rpc(worker.install_static, kwargs=dict(bridge=False))
        llm.collective_rpc(timing_install)
        loaded = time.monotonic_ns()

        warmup = [dict(prompt_token_ids=row["prompt_token_ids"],
                       cache_salt=sha256(f"{run_id}.warmup.{row['request_id']}".encode()).hexdigest())
                  for row in workload["requests"]]
        warm_sampling = SamplingParams(temperature=0.0, ignore_eos=True, min_tokens=WARMUP_TOKENS,
                                       max_tokens=WARMUP_TOKENS, seed=27415, detokenize=False)
        warm = llm.generate(warmup, warm_sampling, use_tqdm=False)
        driver.require(all(len(row.outputs[0].token_ids) == WARMUP_TOKENS for row in warm), "warmup did not complete")
        while core.scheduler.has_requests():
            engine.step()
        llm.collective_rpc(timing_begin)
        warmed = time.monotonic_ns()

        steps = []
        restore = record_steps(core.scheduler, steps)
        sampling = SamplingParams(**SAMPLING, seed=27415, detokenize=False, output_kind=RequestOutputKind.DELTA)
        results = run_frozen_batch(engine, core, sampling, config["request_manifest"], driver.WORKLOAD_SHA256,
                                   f"{run_id}.{arm}", lambda rows: None, lambda row: None, lambda: None)
        drain_steps = 0
        while core.scheduler.has_requests():
            driver.require(drain_steps < 128, "native scheduler or connector failed to drain")
            engine.step()
            drain_steps += 1
        ranks = sorted(llm.collective_rpc(timing_end), key=lambda row: row["rank"])
        fenced = time.monotonic_ns()
        restore()
        driver.require(all(len(rank["forward_ms"]) == len(steps) for rank in ranks),
                       "root forward events do not match nonempty scheduler steps")
        summary = summarize(results, steps, ranks, fenced)
        write_json(output / "requests.json", results)
        write_json(output / "steps.json", dict(steps=steps, ranks=ranks))
        write_json(output / "result.json", dict(
            status="completed", arm=arm, run_id=run_id, installed=installed, drain_steps=drain_steps,
            load_seconds=(loaded - started) / 1e9, warmup_seconds=(warmed - loaded) / 1e9,
            request_tokens_sha256={row["external_id"].rsplit(".", 1)[1]: sha256(json.dumps(row["token_ids"]).encode()).hexdigest()
                                   for row in results["requests"]},
            **summary))
    finally:
        driver._close_engine(llm.llm_engine, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("H", "B"), required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--engine", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.engine:
        run_engine(args.arm, args.inputs, output, args.run_id)
        return
    from fluxmoe.tp2pp1 import pp1_long_driver as driver

    inputs = args.inputs.resolve()
    config = dict(schema=1, arm=args.arm, gpu_uuids=list(driver.GPU_UUIDS), checkpoint=args.checkpoint,
                  inputs=str(inputs), request_manifest=str(inputs / "REQUEST_MANIFEST.json"),
                  source_contract=str(inputs / "TARGET_KV_CAPABILITY.json"))
    output.mkdir(parents=True)
    write_json(output / "config.json", config)
    contract = driver._bound_json(config["source_contract"], driver.SOURCE_CONTRACT_SHA256, "vLLM source contract")
    versions = driver.check_installation(contract)
    # 点配置（含 GPU KV 预算）的身份由交付包 SHA256SUMS 保证，这里取所交付文件的哈希
    point_sha256 = driver.digest(inputs / "POINT.json")
    reuse = driver.verify_assets(config, point_sha256)
    environment = driver.launch_environment(config, output, reuse, point_sha256)
    for name in ("FLUXMOE_PP1_LONG_KV_WITNESS", "NCCL_DEBUG", "NCCL_DEBUG_FILE"):
        del environment[name]
    for name in ("worker-phases", "host-pool", "paper-signals"):
        (output / "method" / name).mkdir(parents=True)
    write_json(output / "launch.json", dict(versions=versions, point_sha256=point_sha256, env_overrides=environment))
    argv = [sys.executable, "-B", "-m", "fluxmoe.tp2pp1.timing", "--engine", "--arm", args.arm, "--inputs", str(inputs),
            "--checkpoint", args.checkpoint, "--output", str(output), "--run-id", args.run_id]
    code = subprocess.call(argv, env={**os.environ, **environment})
    sys.exit(code)


if __name__ in ("__main__", "__mp_main__") and "FLUXMOE_PP1_LONG_WORK" in os.environ:
    from fluxmoe.tp2pp1.pp1_contract import external_environment_state, validate_start_environment
    from fluxmoe.tp2pp1.pp1_long_loader import register_pp1_long_cached_loader

    validate_start_environment()
    external_environment_state()
    register_pp1_long_cached_loader()
if __name__ == "__main__":
    main()
