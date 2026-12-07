"""worker 主机内存的 NUMA 绑定与实测分布。

两卡同时从同一 NUMA 节点读 pinned 内存时，每卡 H2D 带宽从 26.7 GB/s 降到 22–24 GB/s（跨 socket 时为 12.6 GB/s），
因此每个 rank 的主机内存绑到点配置指定的节点上。
"""
import ctypes
import os
from pathlib import Path
import re


def pin_start(node):
    """把本进程的 CPU 限制在 node 所在一路的各 NUMA 节点上，默认内存策略设为优先 node，之后启动的引擎与 worker 都继承。

    worker 在加载时才用 bind() 绑到各自节点，此前分配的约 4.4 GiB/rank 按启动时所在 CPU 的本地节点分配。
    H43 的两次 F5-B 中这部分落在另一路的节点 0 上，B 整槽慢约 1%；其他槽中两 rank 的这部分都在节点 7。
    """
    nodes_dir = Path("/sys/devices/system/node")
    distance = [int(x) for x in (nodes_dir / f"node{node}" / "distance").read_text().split()]
    online = sorted(int(p.name[4:]) for p in nodes_dir.glob("node[0-9]*"))
    # SLIT 距离：本节点 10，同一路的其他节点 12，另一路 32
    same_socket = [n for n, d in zip(online, distance) if d < 20]
    cpus = set()
    for n in same_socket:
        for part in (nodes_dir / f"node{n}" / "cpulist").read_text().strip().split(","):
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
    os.sched_setaffinity(0, cpus)
    numa = ctypes.CDLL("libnuma.so.1")
    numa.numa_set_preferred.argtypes = [ctypes.c_int]
    numa.numa_set_preferred(node)
    return dict(cpu_nodes=same_socket, cpu_count=len(cpus), preferred_node=node)


def bind(node):
    """MPOL_BIND：调用线程此后的分配（含 pinned 内存）只落在 node 上，之后创建的线程继承这一策略。"""
    numa = ctypes.CDLL("libnuma.so.1")
    numa.numa_parse_nodestring.restype = ctypes.c_void_p
    numa.numa_set_membind.argtypes = [ctypes.c_void_p]
    numa.numa_set_membind(numa.numa_parse_nodestring(str(node).encode()))


def placement():
    """本进程已分配的内存在各 NUMA 节点上的字节数。"""
    total = {}
    for line in open("/proc/self/numa_maps"):
        page = int(re.search(r"kernelpagesize_kB=(\d+)", line).group(1)) * 1024 if "kernelpagesize_kB" in line else 4096
        for node, pages in re.findall(r" N(\d+)=(\d+)", line):
            total[node] = total.get(node, 0) + int(pages) * page
    return total
