"""Prepare the exact PP1 H/B long configuration and gate the extended KV scope."""
from copy import copy
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import resource
import sys


ROOT = Path(__file__).resolve().parents[2]
A_PACKAGE = Path("/run/media/steve/Lenovo/FluxMoE论文复现/results/tp2pp1-short-a1-prep.IkcIlWaU")
B_PACKAGE = Path("/run/media/steve/Lenovo/FluxMoE论文复现/results/tp2pp1-full-numeric-prep.oq98hnk8")
A_RAW = Path("/run/media/steve/Lenovo/FluxMoE论文复现/results/tp2pp1-short-a1-prep.IkcIlWaU/received.qBMBHfQT/raw")
B_RAW = Path("/run/media/steve/Lenovo/FluxMoE论文复现/results/codex-four-thread-handoff.TbHV6Yvp/work/01-rope-owner/checks/full-model-b1-operation.zHxKNCeP/recovery.dmdysdoX/raw")
A_RECOVERY = Path("/run/media/steve/Lenovo/FluxMoE论文复现/results/codex-four-thread-handoff.TbHV6Yvp/work/01-rope-owner/checks/a1-operation.vTI8DDjZ/recovery.5rgKuLC4/RECOVERY_VERIFICATION.json")
B_OPERATION = Path("/run/media/steve/Lenovo/FluxMoE论文复现/results/codex-four-thread-handoff.TbHV6Yvp/work/01-rope-owner/checks/full-model-b1-operation.zHxKNCeP/result.json")
CACHE = A_PACKAGE/"origin/cache512.target-manifest.json"
PAPER = Path("/run/media/steve/Lenovo/FluxMoE论文复现/fluxmoe.pdf")
POINT = "M-A40-P32-L4096-HB"
ARM = {"H":"A","B":"B","O":"O","O8":"O8"}
GIB = 2**30
GPU_KV = 4*GIB
HOST_KV = 24*GIB
MAX_LEN = 5232
KV_LAYOUT = "LBHNC"
CONTEXT_TOKENS = 4096
FLAGS = dict(formal_performance_allowed=False,full_model_audit_passed=False)


def workload_name(count, output_tokens):
    """负载点名：B_cfg 条请求、每条输出 output_tokens 个 token。"""
    return f"M-A40-P{count}-L{output_tokens}-HB"


def need(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def save(path, obj):
    with Path(path).open("x") as stream:
        print(json.dumps(obj,indent=2,allow_nan=False),file=stream)


def object_sha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def long_policy(cache, arm, gpu_kv=GPU_KV, runtime=2*GIB, host_kv=HOST_KV):
    from fluxmoe.tp2pp1.pp1_cache import cache_view, load_exact
    from fluxmoe.tp2pp1.pp1_policy import Budget, specs_from_manifest, text_key

    need(arm in ARM,"long scope requires H, B, O or O8")
    source, prior = load_exact(cache,ARM[arm])
    view = cache_view(source)
    ranks = {}
    for rank in range(2):
        row = prior["ranks"][str(rank)]
        budget = replace(Budget(**row["budget_parameters"]),kv=gpu_kv,runtime=runtime)
        specs = specs_from_manifest(view,rank)
        backends = {text_key(k):v for k,v in row["plan"]["backends"].items()}
        account = budget.account(specs,backends)
        need(account["fits"] and account["pinned_CPU_bytes"]==row["plan"]["budget"]["pinned_CPU_bytes"],
             "long PP1 GPU budget or CPU backing differs")
        ranks[str(rank)] = dict(row,budget_parameters=asdict(budget),plan=dict(row["plan"],budget=account))
    return source,dict(prior,ranks=ranks,protocol=f"tp2pp1-static-{arm.lower()}-cache512-long-v1",
                       host_KV_budget_bytes_aggregate=host_kv,declared_KV_layout=KV_LAYOUT,**FLAGS)


def point_gpu_kv():
    """当前点配置的每 rank GPU KV 字节数；点文件的哈希由加载器另行核对。"""
    return read(os.environ["FLUXMOE_PP1_LONG_POINT"])["GPU_KV"]["bytes_per_rank"]


def point_max_batched_tokens():
    return read(os.environ["FLUXMOE_PP1_LONG_POINT"])["configuration"]["max_num_batched_tokens"]


def point_max_num_seqs():
    return read(os.environ["FLUXMOE_PP1_LONG_POINT"])["configuration"]["max_num_seqs"]


def point_host_kv():
    """当前点配置的聚合 host-KV 字节数（两 rank 之和）。"""
    return read(os.environ["FLUXMOE_PP1_LONG_POINT"])["host_KV"]["aggregate_bytes"]


def point_host_memory_node(rank):
    return read(os.environ["FLUXMOE_PP1_LONG_POINT"])["configuration"]["host_memory_nodes"][rank]


def point_releases_cpu_backups():
    """点配置是否要求加载后释放 CPU 上的专家原始权重（B_cfg=128 起的扫描点）。"""
    return read(os.environ["FLUXMOE_PP1_LONG_POINT"])["configuration"].get("release_cpu_expert_backups", False)


def validate_long_config(config, model_config):
    """Keep all short model/parallel guards and allow only the exact new KV scope."""
    from fluxmoe.ep2_contract import validate_config as validate_original

    cache = config.cache_config
    scheduler = config.scheduler_config
    transfer = config.kv_transfer_config
    need(model_config.max_model_len==MAX_LEN and config.use_v2_model_runner is True,"long V2 model envelope differs")
    need(scheduler.max_num_seqs==point_max_num_seqs() and scheduler.max_num_batched_tokens==point_max_batched_tokens()
         and scheduler.enable_chunked_prefill is True,"long scheduler envelope differs")
    need(cache.block_size==16 and cache.kv_cache_memory_bytes==point_gpu_kv()
         and cache.kv_offloading_size==point_host_kv()//GIB and cache.kv_offloading_backend=="native"
         and cache.enable_prefix_caching is False,"long KV budget/backend differs")
    need(transfer is not None and transfer.kv_connector=="OffloadingConnector"
         and transfer.kv_role=="kv_both" and transfer.kv_connector_extra_config=={"cpu_bytes_to_use":point_host_kv()}
         and not getattr(transfer,"kv_connector_module_path",None),"exact native CPU connector required")
    need("expandable_segments:True" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF",""),"KV allocator incompatible")
    old_view = copy(config)
    old_view.kv_transfer_config = None
    old_view.cache_config = copy(cache)
    old_view.cache_config.kv_offloading_size = None
    validate_original(old_view,model_config)


def qualified_long_cache():
    """Check the immutable long plan and reconstruct policy using the original cache."""
    from fluxmoe.tp2pp1.pp1_cache import cache_view

    point_file = Path(os.environ["FLUXMOE_PP1_LONG_POINT"])
    need(sha(point_file)==os.environ["FLUXMOE_PP1_LONG_POINT_SHA256"],"long point config changed")
    point = read(point_file)
    shape = point["configuration"]
    need(point["experiment"]==workload_name(shape["B_cfg"],shape["output_tokens_each"])
         and point["sequence"]["automatic_retries"]==0,"wrong long PP1 scope")
    arm = os.environ["FLUXMOE_PP1_LONG_ARM"]
    need(arm in ARM,"wrong long PP1 arm")
    source,policy = long_policy(os.environ["FLUXMOE_PAPER_FULL_CACHE"],arm,point["GPU_KV"]["bytes_per_rank"],
                                point["rank_gpu_and_expert_budgets"][arm][0]["runtime_reserve_bytes"],
                                point["host_KV"]["aggregate_bytes"])
    policy_path = Path(os.environ["FLUXMOE_PAPER_PLANS"])
    need(sha(policy_path)==point["arm_policy_sha256"][arm] and read(policy_path)==policy,"long static policy differs")
    return ARM[arm],cache_view(source),policy


def prior_cost(raw, arm):
    paged = raw/"evidence"/f"case-unprofiled-{arm}1"/"paged"
    with (paged/"frontend-stages.jsonl").open() as stream:
        stages = [json.loads(line) for line in stream]
    init, = [row["duration_ns"]/1e9 for row in stages
             if row["stage"]=="engine_initialize" and row["event"]=="end" and row["status"]=="completed"]
    run = read(paged/"run.json")
    batch = run["batches"][-1]
    need(batch["phase"]=="clean-replay","missing retained clean batch")
    return dict(short_initialization_seconds=init,short_clean_batch_seconds=batch["elapsed_ns"]/1e9,
                run_sha256=sha(paged/"run.json"),frontend_stage_sha256=sha(paged/"frontend-stages.jsonl"))


def build_point():
    from fluxmoe.tp2pp1.pp1_cache import load_exact
    from fluxmoe.ep2_contract import kv_geometry

    prompt_path = ROOT/"REQUEST_MANIFEST.json"
    prompts = read(prompt_path)
    need(prompts["experiment"]==POINT and len(prompts["requests"])==32 and prompts["total_output_tokens"]==131072,
         "frozen 32x4096 prompt extent differs")
    need(prompts["prompt_length"]["max"]+CONTEXT_TOKENS<=MAX_LEN,"prompt length exceeds context")
    a_receipt,b_receipt = read(A_RECOVERY),read(B_OPERATION)
    need(a_receipt["original_experiment_status"]=="MATCHED_LAYOUT_STRICT_PP1_A1_COMPLETED"
         and b_receipt["status"]=="MATCHED_LAYOUT_STRICT_PP1_B1_COMPLETED","both short GPU qualifications required")
    a_case = A_RAW/"evidence/case-unprofiled-A1/static-policy.json"
    b_case = B_RAW/"evidence/case-unprofiled-B1/static-policy.json"
    history = {"H":a_case,"B":b_case}
    policies = {}
    for arm in ARM:
        _,old = load_exact(CACHE,ARM[arm])
        need(old==read(history[arm]),"exact short placement rebuild differs from actual "+arm)
        _,policies[arm] = long_policy(CACHE,arm)
    limits = read(A_PACKAGE/"delivery/UNPROFILED_PROTOCOL.json")
    b_limits = read(B_PACKAGE/"delivery/UNPROFILED_PROTOCOL.json")
    need(all(limits[key]==b_limits[key] for key in ("tolerances","limits","selected_gpu_indices","selected_gpu_uuids")),
         "short A/B resource or numeric scope differs")
    target = read(ROOT/"TARGET_KV_SOURCE_READBACK.json")
    worker = read(ROOT/"TARGET_KV_WORKER_READBACK.json")
    need(target["versions"]["vllm"]=="0.29.0","pinned target version differs")
    facts = read(ROOT/"TARGET_KV_CAPABILITY.json")
    need(facts["status"]=="TARGET_NATIVE_CPU_KV_SOURCE_PATH_CPU_CHECKED","target source gates missing")
    short = {"H":prior_cost(A_RAW,"A"),"B":prior_cost(B_RAW,"B")}
    for arm,p in policies.items():
        count = max(r["expected_per_forward"]["h2d_bytes"] for r in p["ranks"].values())
        lower = count*(CONTEXT_TOKENS-1)/32e9
        short[arm].update(pinned_expert_transfer_lower_bound_seconds=lower,
                          initial_plus_transfer_lower_bound_seconds=short[arm]["short_initialization_seconds"]+lower,
                          recorded_short_watchdog_seconds=limits["limits"]["watchdog_seconds"])
        need(short[arm]["initial_plus_transfer_lower_bound_seconds"]>limits["limits"]["phase_seconds"],
             "recheck the time feasibility argument")
        save(ROOT/f"STATIC_POLICY_{arm}.json",p)
    ranks = {arm:[row["plan"]["budget"] for row in policy["ranks"].values()] for arm,policy in policies.items()}
    plan = dict(schema=1,status="LONG_FIRST_POINT_LOCAL_CONFIGURATION_READY_QUALIFICATION_PENDING",
                experiment=POINT,figure_scope=["Figure 5(a) Mixtral Bcfg=32","Figure 6(b) Mixtral Bcfg=32",
                                               "Table 4 Mixtral Bcfg=32"],paper_sha256=sha(PAPER),
                platform=dict(boards="2x NVIDIA A40",link="NV4",topology="TP2/PP1/EP2/DP1",
                              physical_gpu_indices=limits["selected_gpu_indices"],physical_gpu_uuids=limits["selected_gpu_uuids"],
                              paper_board="2x L40S",paper_host_KV_bytes=512_000_000_000),
                request_manifest_sha256=sha(prompt_path),configuration=dict(B_cfg=32,output_tokens_each=CONTEXT_TOKENS,
                    offline_all_initially_available=True,seed=27415,sampling=dict(temperature=0.0,ignore_eos=True,
                        min_tokens=CONTEXT_TOKENS,max_tokens=CONTEXT_TOKENS,n=1,skip_reading_prefix_cache=False),
                    max_model_len=MAX_LEN,max_num_batched_tokens=128,max_num_seqs=32,enable_chunked_prefill=True,
                    eager=True,dtype="bfloat16",attention_backend="TRITON_ATTN",moe_backend="triton",async_scheduling=False),
                cache512_sha256=sha(CACHE),arm_policy_sha256={arm:sha(ROOT/f"STATIC_POLICY_{arm}.json") for arm in ARM},
                source_baseline=dict(A1_manifest_sha256=sha(A_PACKAGE/"delivery/delivery_manifest.json"),
                                     B1_manifest_sha256=sha(B_PACKAGE/"delivery/delivery_manifest.json"),
                                     H_short_recovery_sha256=sha(A_RECOVERY),B_short_operation_sha256=sha(B_OPERATION),
                                     original_short_policy_match_both=True),
                target_versions=target["versions"],target_native_CPU_KV_capability_sha256=sha(ROOT/"TARGET_KV_CAPABILITY.json"),
                GPU_KV=dict(bytes_per_rank=GPU_KV,layout=KV_LAYOUT,**kv_geometry(MAX_LEN,GPU_KV)),
                host_KV=dict(backend="native",connector="OffloadingConnector",role="kv_both",aggregate_bytes=HOST_KV,
                             nominal_bytes_per_rank=HOST_KV//2,cpu_bytes_to_use=HOST_KV,
                             independent_same_request_restore_required=True,enable_gpu_prefix_cache=False,
                             same_request_namespace_required=True,observed_shm_free_bytes=worker["shm_free_bytes"]),
                actual_input_full_history_payload_bytes=prompts["kv_full_history"]["total_payload_bytes_two_ranks"],
                rank_gpu_and_expert_budgets=ranks,original_numeric_tolerances=limits["tolerances"],
                inherited_owned_RSS_cap_bytes=limits["limits"]["owned_RSS_bytes"],
                inherited_numeric_evidence_cap_bytes=limits["limits"]["numeric_bytes"],
                inherited_WORK_cap_bytes=limits["limits"]["all_work_bytes"],
                duration_feasibility=dict(status="OLD_SHORT_PHASE_AND_WATCHDOG_INSUFFICIENT_NEW_BOUND_NEEDED",
                                           model_step_minimum=CONTEXT_TOKENS-1,optimistic_PCIe_bytes_per_second=32_000_000_000,
                                           prior=short,used_only_for_capacity_planning=True),
                sequence=dict(qualification_attempts_per_arm=1,formal_repetitions_per_arm=5,
                              max_concurrent_engines=1,automatic_retries=0,qualifications_must_precede_formal=True),
                actual_qualification_runs=0,actual_formal_runs=0,GPU_start_ready=False,**FLAGS)
    save(ROOT/"POINT.json",plan)
    pairs = (("H","B"),("B","H"),("H","B"),("B","H"),("H","B"))
    matrix = [dict(run_id=arm+"-Q1",arm=arm,stage="qualification",repeat_index=1,requires_qualified=[],
                   previous_must_close=None if arm=="H" else "H-Q1")
              for arm in ARM]
    for index,pair in enumerate(pairs,1):
        for arm in pair:
            matrix.append(dict(run_id=f"{arm}-R{index}",arm=arm,stage="formal",repeat_index=index,pair=index,
                               requires_qualified=["H-Q1","B-Q1"],previous_must_close=matrix[-1]["run_id"]))
    binding = sha(ROOT/"POINT.json")
    for row in matrix:
        row["pre_registration_sha256"] = object_sha(dict(point_sha256=binding,slot=row))
        row["status"]="PENDING"
    save(ROOT/"RUN_MATRIX.json",dict(status="PRE_REGISTERED_NO_GPU_EXECUTION",experiment=POINT,point_sha256=binding,
                                    order=matrix,formal_runs=10,qualification_runs=2,
                                    independent_fresh_engine_each_slot=True,**FLAGS))
    return plan


def main():
    need(os.environ.get("CUDA_VISIBLE_DEVICES")=="","local CPU checks must hide CUDA")
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_CPU,(50,50))
    resource.setrlimit(resource.RLIMIT_AS,(1024*2**20,)*2)
    sys.path.insert(0, str(A_PACKAGE/"delivery"))
    plan = build_point()
    print(json.dumps(dict(status=plan["status"],point_sha256=sha(ROOT/"POINT.json"),
                          policy_sha256=plan["arm_policy_sha256"],run_matrix_sha256=sha(ROOT/"RUN_MATRIX.json"),
                          duration_feasibility=plan["duration_feasibility"]),indent=2))


if __name__=="__main__":
    main()
