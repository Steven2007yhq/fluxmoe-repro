"""由首点的输入生成扫描点（其他 B_cfg 或输出长度）的输入目录。

GPU KV、运行时预留、主机内存绑定、调度参数、采样种子与原生库都与首点相同；换上新的请求清单，
max_num_seqs 取 B_cfg，host-KV 取能放下全部请求完整历史与预热请求的最小整 GiB（每 rank），
因而运行中 host-KV 不会满、不会淘汰。主机内存另设两项：大于 64 MiB 的 pinned 分配不按 2 的幂取整、释放时不缓存；
加载器建好静态放置后即释放留在 CPU 的专家原始权重。两臂策略随 host-KV 重新生成，点配置更新相应字段。
用法：python -m fluxmoe.tp2pp1.sweep_point BASE_INPUTS REQUEST_MANIFEST CACHE512_MANIFEST OUT_DIR
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

from fluxmoe.tp2pp1.pp1_long_config import GIB, long_policy, workload_name

WARMUP_TOKENS = 32


def host_kv_bytes(manifest):
    """每 rank 需要的 host-KV 块数（每块 16 token、每 rank 1 MiB）：计时请求的完整历史加预热请求，向上取整到 GiB。"""
    blocks = manifest["kv_full_history"]["logical_blocks_per_rank"]
    blocks += sum(-(-(row["prompt_tokens"] + WARMUP_TOKENS) // 16) for row in manifest["requests"])
    return 2 * -(-blocks // 1024) * GIB


def main():
    base, manifest_path, cache, out = (Path(a) for a in sys.argv[1:5])
    manifest = json.loads(manifest_path.read_text())
    count, output_tokens = manifest["request_count"], manifest["output_tokens_per_request"]
    point = json.loads((base / "POINT.json").read_text())
    out.mkdir()
    shutil.copy2(manifest_path, out / "REQUEST_MANIFEST.json")
    for name in ("SHORT_REUSE.json", "TARGET_KV_CAPABILITY.json"):
        shutil.copy2(base / name, out / name)

    host_kv = host_kv_bytes(manifest)
    kv = point["GPU_KV"]["bytes_per_rank"]
    runtime = point["rank_gpu_and_expert_budgets"]["B"][0]["runtime_reserve_bytes"]
    for arm in "HB":
        _, policy = long_policy(str(cache), arm, kv, runtime, host_kv)
        text = json.dumps(policy, indent=2, allow_nan=False) + "\n"
        (out / f"STATIC_POLICY_{arm}.json").write_text(text)
        point["arm_policy_sha256"][arm] = hashlib.sha256(text.encode()).hexdigest()
        point["rank_gpu_and_expert_budgets"][arm] = [policy["ranks"][r]["plan"]["budget"] for r in ("0", "1")]

    shape = point["configuration"]
    shape.update(B_cfg=count, output_tokens_each=output_tokens, max_num_seqs=count,
                 sampling=dict(shape["sampling"], min_tokens=output_tokens, max_tokens=output_tokens),
                 pinned_max_cached_size_mb=64, release_cpu_expert_backups=True)
    point["experiment"] = workload_name(count, output_tokens)
    point["figure_scope"] = [f"Figure 5 Mixtral Bcfg={count} output={output_tokens}",
                             f"Figure 6(b) Mixtral Bcfg={count} output={output_tokens}",
                             f"Table 4/5 Mixtral Bcfg={count} output={output_tokens}"]
    point["request_manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    point["host_KV"].update(aggregate_bytes=host_kv, nominal_bytes_per_rank=host_kv // 2, cpu_bytes_to_use=host_kv)
    point["actual_input_full_history_payload_bytes"] = manifest["kv_full_history"]["total_payload_bytes_two_ranks"]
    point["status"] = "FORMAL_SWEEP_POINT_DFLOAT11_GPU_KV_AS_FIRST_POINT"
    (out / "POINT.json").write_text(json.dumps(point, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    print("POINT", hashlib.sha256((out / "POINT.json").read_bytes()).hexdigest(),
          "host-KV %d GiB aggregate" % (host_kv // GIB), point["arm_policy_sha256"])
    for arm in "HB":
        for b in point["rank_gpu_and_expert_budgets"][arm]:
            assert b["fits"], (arm, b)


if __name__ == "__main__":
    main()
