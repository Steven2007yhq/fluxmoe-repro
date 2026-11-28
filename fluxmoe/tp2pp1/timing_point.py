"""按 B 臂显存探测生成首点正式运行的点配置：实测运行时占用写入账本，KV 取两臂在 90% 预算内的最大共同值。
预算口径同 vLLM：90% 预算只管 vLLM 初始显存快照之后新增的占用，快照时已有的 CUDA 上下文、模块与 NCCL 不计入。

用法：python -m fluxmoe.tp2pp1.timing_point PROBE_JSON BASE_INPUTS CACHE_MANIFEST OUT_DIR HOST_MEMORY_NODES
HOST_MEMORY_NODES 为各 rank 主机内存绑定的 NUMA 节点，按 rank 顺序以逗号分隔，如 7,4。
"""
import hashlib
import json
import sys
from pathlib import Path

from fluxmoe.ep2_contract import kv_geometry
from fluxmoe.tp2pp1.pp1_long_config import MAX_LEN, long_policy

probe, base, cache, out = (Path(a) for a in sys.argv[1:5])
nodes = [int(n) for n in sys.argv[5].split(",")]
memory = json.loads(probe.read_text())["memory"]
point = json.loads((base / "POINT.json").read_text())
page = 2**20
budgets = point["rank_gpu_and_expert_budgets"]
assert point["configuration"]["max_num_batched_tokens"] == 8192
runtime = 0
for row in memory:
    b = budgets["B"][row["rank"]]
    assert b["GPU_limit_bytes"] == int(row["total_bytes"] * 0.9)
    used = b["dense_bytes"] + b["KV_bytes"] + b["reusable_two_layer_bytes"] + b["compressed_source_bytes"]
    runtime = max(runtime, row["peak_used_bytes"] - row["init_used_bytes"] - used)
runtime = -(-runtime // page) * page
kv = min(b["GPU_limit_bytes"] - b["dense_bytes"] - runtime - b["reusable_two_layer_bytes"] - b["compressed_source_bytes"]
         for arm in "HB" for b in budgets[arm]) // page * page
print("runtime reserve %.3f GiB, common KV %.3f GiB = %d blocks" % (runtime / 2**30, kv / 2**30, kv // page))
out.mkdir()
for arm in "HB":
    _, policy = long_policy(str(cache), arm, kv, runtime, point["host_KV"]["aggregate_bytes"])
    text = json.dumps(policy, indent=2, allow_nan=False) + "\n"
    (out / f"STATIC_POLICY_{arm}.json").write_text(text)
    point["arm_policy_sha256"][arm] = hashlib.sha256(text.encode()).hexdigest()
    budgets[arm] = [policy["ranks"][r]["plan"]["budget"] for r in ("0", "1")]
    for b in budgets[arm]:
        assert b["fits"], (arm, b)
        print(arm, "total %.3f GiB margin %.4f GiB" % (b["total_GPU_bytes"] / 2**30, b["GPU_margin_bytes"] / 2**30))
point["GPU_KV"] = dict(point["GPU_KV"], bytes_per_rank=kv, **kv_geometry(MAX_LEN, kv))
point["GPU_KV"]["derivation"] = ("B 臂探测（max_num_batched_tokens=8192，一步满额 prefill）实测各 rank 峰值显存，"
                                 "扣除 vLLM 初始快照时的占用与账本中的 dense、KV、两层复用块、压缩源后取较大者为运行时预留；"
                                 "KV 取两臂各 rank 在 90% 预算内余量的最小值")
point["configuration"]["host_memory_nodes"] = nodes
point["status"] = "FORMAL_FIRST_POINT_MAX_BATCHED_8192_GPU_KV_MAX_COMMON"
(out / "POINT.json").write_text(json.dumps(point, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
