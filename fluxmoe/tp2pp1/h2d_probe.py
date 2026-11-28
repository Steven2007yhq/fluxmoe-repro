"""按 B 臂的拷贝模式单独测 H2D 带宽，放在计时槽前后各跑一次。

每卡一个新进程，卡与主机内存节点都按点配置，按层序分配与该卡 B 臂 CPU 专家同样大小的 pinned buffer
（每层一个，gate_up 224 MiB、down 112 MiB，两卡按层交替），在一条 stream 上逐个拷到 GPU，
用 CUDA event 计每次拷贝。依次测 rank 0 单独、rank 1 单独、两卡同时。与槽内逐层的 CPU 卸载时间对照：
探测与引擎同慢说明是系统状态，只有引擎慢说明与引擎实例的内存分配有关。
用法：python -m fluxmoe.tp2pp1.h2d_probe POINT.json OUTPUT.json
"""
import json
import multiprocessing
import multiprocessing.connection
import os
import statistics
import sys
from pathlib import Path

from fluxmoe.tp2pp1.pp1_cache import cpu_keys
from fluxmoe.tp2pp1.pp1_long_driver import GPU_UUIDS
from fluxmoe.tp2pp1.pp1_policy import RAW

PASSES = 10


def measure(rank, gpu, node, alloc_conf, barrier, queue):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    if alloc_conf:
        os.environ["PYTORCH_ALLOC_CONF"] = alloc_conf
    from fluxmoe.tp2pp1.host_numa import bind, placement
    bind(node)
    import torch
    sizes = [RAW[key.projection] for key in cpu_keys(rank, "B")]
    sources = [torch.empty(size, dtype=torch.uint8, pin_memory=True) for size in sizes]
    for s in sources:
        s.fill_(1)
    target = torch.empty(max(sizes), dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for s in sources:  # 预热一遍
            target[:s.numel()].copy_(s, non_blocking=True)
    stream.synchronize()
    barrier.wait()
    events = []
    with torch.cuda.stream(stream):
        for _ in range(PASSES):
            for s in sources:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record(stream)
                target[:s.numel()].copy_(s, non_blocking=True)
                end.record(stream)
                events.append((begin, end))
    stream.synchronize()
    ms = [b.elapsed_time(e) for b, e in events]
    queue.put(dict(rank=rank, node=node, gpu=gpu, buffer_bytes=sizes, copies=len(ms),
                   mean_ms=statistics.fmean(ms), median_ms=statistics.median(ms), min_ms=min(ms), max_ms=max(ms),
                   GB_per_s=sum(sizes) * PASSES / sum(ms) / 1e6, host_numa_bytes=placement(), copy_ms=ms))


def run(ranks, gpus, nodes, alloc_conf):
    context = multiprocessing.get_context("spawn")
    barrier, queue = context.Barrier(len(ranks)), context.Queue()
    workers = [context.Process(target=measure, args=(r, gpus[r], nodes[r], alloc_conf, barrier, queue)) for r in ranks]
    for w in workers:
        w.start()
    pending = list(workers)
    while pending:
        ready = multiprocessing.connection.wait([w.sentinel for w in pending])
        for w in [w for w in pending if w.sentinel in ready]:
            w.join()
            pending.remove(w)
            if w.exitcode != 0:
                barrier.abort()  # 另一个进程不再等在 barrier 上
    assert all(w.exitcode == 0 for w in workers), [w.exitcode for w in workers]
    return sorted((queue.get() for _ in ranks), key=lambda x: x["rank"])


def main():
    point, output = Path(sys.argv[1]), Path(sys.argv[2])
    shape = json.loads(point.read_text())["configuration"]
    gpus, nodes = shape.get("gpu_uuids", GPU_UUIDS), shape["host_memory_nodes"]
    limit = shape.get("pinned_max_cached_size_mb")
    alloc_conf = f"pinned_max_round_threshold_mb:{limit},pinned_max_cached_size_mb:{limit}" if limit else None
    result = dict(passes=PASSES, alone=[*run([0], gpus, nodes, alloc_conf), *run([1], gpus, nodes, alloc_conf)],
                  concurrent=run([0, 1], gpus, nodes, alloc_conf))
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
