"""worker 主机内存的 NUMA 绑定与实测分布。

两卡同时从同一 NUMA 节点读 pinned 内存时，每卡 H2D 带宽从 26.7 GB/s 降到 22–24 GB/s（跨 socket 时为 12.6 GB/s），
因此每个 rank 的主机内存绑到点配置指定的节点上。
"""
import ctypes
import re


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
