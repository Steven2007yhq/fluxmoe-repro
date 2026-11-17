"""测 pinned 主机内存所在 NUMA 节点对 H2D 带宽的影响：单卡逐节点，以及两卡同时拷贝的各种节点组合。

用法：CUDA_VISIBLE_DEVICES=3,4 python numa_h2d.py 0,3,4,7 OUT.json
"""
import ctypes
import json
import sys

import torch

numa = ctypes.CDLL("libnuma.so.1")
numa.numa_parse_nodestring.restype = ctypes.c_void_p
numa.numa_set_membind.argtypes = [ctypes.c_void_p]

CHUNK = 256 << 20  # 与 pager 单次拷贝同量级（gate_up 235 MB）
SLICES = 8         # 每个源缓冲 2 GiB，轮流拷不同切片，避开 CPU 缓存
COPIES = 16
ROUNDS = 3


def pinned_on(node):
    numa.numa_set_membind(numa.numa_parse_nodestring(str(node).encode()))
    buf = torch.empty(CHUNK * SLICES, dtype=torch.uint8, pin_memory=True)
    buf.fill_(1)
    numa.numa_set_localalloc()
    return buf


def placement(buf):
    """读 /proc/self/numa_maps，返回缓冲所在映射在各节点上的页数。"""
    ptr, best = buf.data_ptr(), None
    for line in open("/proc/self/numa_maps"):
        start = int(line.split()[0], 16)
        if start <= ptr and (best is None or start > best[0]):
            best = (start, line)
    return {f[1:].split("=")[0]: int(f.split("=")[1]) for f in best[1].split() if f[0] == "N" and "=" in f}


def measure(pairs, dst, streams):
    """pairs 为 [(设备, 源缓冲)]，各卡在自己的流上同时拷 COPIES 次；返回每轮每卡的 GB/s，首轮预热丢弃。"""
    rounds = []
    for _ in range(ROUNDS + 1):
        marks = []
        for device, src in pairs:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.device(device), torch.cuda.stream(streams[device]):
                start.record()
                for i in range(COPIES):
                    k = i % SLICES
                    dst[device].copy_(src[k * CHUNK:(k + 1) * CHUNK], non_blocking=True)
                end.record()
            marks.append((start, end))
        for device, _ in pairs:
            torch.cuda.synchronize(device)
        rounds.append([round(CHUNK * COPIES / (s.elapsed_time(e) / 1e3) / 1e9, 2) for s, e in marks])
    return rounds[1:]


def main():
    nodes, out = [int(n) for n in sys.argv[1].split(",")], sys.argv[2]
    devices = range(torch.cuda.device_count())
    src = {n: [pinned_on(n) for _ in devices] for n in nodes}
    dst = {d: torch.empty(CHUNK, dtype=torch.uint8, device=d) for d in devices}
    streams = {d: torch.cuda.Stream(device=d) for d in devices}
    result = dict(chunk_bytes=CHUNK, copies=COPIES, rounds=ROUNDS,
                  devices=[str(torch.cuda.get_device_properties(d).uuid) for d in devices],
                  placement={n: [placement(b) for b in src[n]] for n in nodes}, single=[], pair=[])
    for d in devices:
        for n in nodes:
            result["single"].append(dict(device=d, node=n, GBps=measure([(d, src[n][d])], dst, streams)))
    for a in nodes:
        for b in nodes:
            result["pair"].append(dict(nodes=[a, b], GBps=measure([(0, src[a][0]), (1, src[b][1])], dst, streams)))
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
