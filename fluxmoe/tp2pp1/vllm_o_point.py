"""由某个 H/B 点的输入生成同一负载下 vLLM-O 基线的输入目录。

vLLM-O 前面的层 BF16 常驻 GPU，末若干层整层放 CPU（O 为末 12 层，O8 为末 8 层），第 l 层释放时预取第 l+2 层（两块共用缓冲）。
请求清单、host-KV、运行时预留、主机内存绑定、调度参数与原生库都与该点相同；GPU KV 取这一布局在 90% 显存预算内
两 rank 都能放下的最大值（按 MiB 取整）。
用法：python -m fluxmoe.tp2pp1.vllm_o_point ARM BASE_INPUTS CACHE512_MANIFEST OUT_DIR（ARM 为 O 或 O8）
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

from fluxmoe.ep2_contract import kv_geometry
from fluxmoe.tp2pp1.pp1_long_config import MAX_LEN, long_policy
from fluxmoe.tp2pp1.static_placement import O_FIRST_CPU_LAYER

MIB = 2**20


def main():
    arm = sys.argv[1]
    base, cache, out = (Path(a) for a in sys.argv[2:5])
    first = O_FIRST_CPU_LAYER[arm]
    point = json.loads((base / "POINT.json").read_text())
    runtime = point["rank_gpu_and_expert_budgets"]["B"][0]["runtime_reserve_bytes"]
    host_kv = point["host_KV"]["aggregate_bytes"]
    # KV 为 0 时的余量即这一布局能给 KV 的最大字节数
    _, empty = long_policy(str(cache), arm, 0, runtime, host_kv)
    kv = min(empty["ranks"][r]["plan"]["budget"]["GPU_margin_bytes"] for r in ("0", "1")) // MIB * MIB
    _, policy = long_policy(str(cache), arm, kv, runtime, host_kv)
    out.mkdir()
    for name in ("REQUEST_MANIFEST.json", "SHORT_REUSE.json", "TARGET_KV_CAPABILITY.json"):
        shutil.copy2(base / name, out / name)
    text = json.dumps(policy, indent=2, allow_nan=False) + "\n"
    (out / f"STATIC_POLICY_{arm}.json").write_text(text)
    point["arm_policy_sha256"] = {arm: hashlib.sha256(text.encode()).hexdigest()}
    point["rank_gpu_and_expert_budgets"] = {arm: [policy["ranks"][r]["plan"]["budget"] for r in ("0", "1")]}
    point["GPU_KV"] = dict(point["GPU_KV"], bytes_per_rank=kv, **kv_geometry(MAX_LEN, kv))
    point["GPU_KV"]["derivation"] = (f"vLLM-O：第 0–{first - 1} 层 BF16 常驻、第 {first}–31 层整层放 CPU，KV 取该布局在 90% 预算内"
                                     "两 rank 余量的最小值；运行时预留与 H/B 相同")
    point["status"] = "FORMAL_VLLM_O_BASELINE"
    (out / "POINT.json").write_text(json.dumps(point, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    for b in point["rank_gpu_and_expert_budgets"][arm]:
        assert b["fits"], b
    print("POINT", hashlib.sha256((out / "POINT.json").read_bytes()).hexdigest(),
          "GPU KV %d MiB/rank" % (kv // MIB), point["arm_policy_sha256"],
          "pinned CPU %.2f GiB/rank" % (point["rank_gpu_and_expert_budgets"][arm][0]["pinned_CPU_bytes"] / 2**30))


if __name__ == "__main__":
    main()
