"""把点配置换到另一对卡：只改各 rank 的 GPU 与主机内存绑定节点，其余字段不变。

用法：python -m fluxmoe.tp2pp1.move_point IN_POINT OUT_POINT GPU_UUIDS HOST_MEMORY_NODES
两者都按 rank 顺序以逗号分隔，如 GPU-52772f42-...,GPU-e81a0988-... 与 4,7。
"""
import json
import sys
from pathlib import Path

source, target = Path(sys.argv[1]), Path(sys.argv[2])
point = json.loads(source.read_text())
point["configuration"]["gpu_uuids"] = sys.argv[3].split(",")
point["configuration"]["host_memory_nodes"] = [int(n) for n in sys.argv[4].split(",")]
target.write_text(json.dumps(point, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
