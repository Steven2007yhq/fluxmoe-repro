"""Manual-only experimental full Mixtral PP4 correctness. Never a benchmark.

Each A/B side is a new engine process; full-vocabulary logits are captured on
PP's last stage and compared after workers close. CPU preparation/load/profiling
and these deliberately synchronizing diagnostics are not performance results.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback


def write(path,value):
    with Path(path).open("x") as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write("\n")


def source_id():
    root=Path(__file__).resolve().parent.parent
    files=sorted([*root.glob("fluxmoe/**/*.py"),*root.glob("native/*.cu"),*root.glob("native/*.cpp"),root/"fluxmoe/pp4_vllm_source_contract.json"])
    return hashlib.sha256("".join(str(p.relative_to(root))+" "+hashlib.sha256(p.read_bytes()).hexdigest()+"\n" for p in files).encode()).hexdigest()


def engine_config():
    return dict(dtype="bfloat16",tensor_parallel_size=1,pipeline_parallel_size=4,
        distributed_executor_backend="mp",enforce_eager=True,seed=27415,
        max_model_len=512,max_num_seqs=3,max_num_batched_tokens=128,
        enable_chunked_prefill=True,enable_prefix_caching=False,
        kv_cache_memory_bytes=17*2**20,gpu_memory_utilization=0.80,block_size=16,
        async_scheduling=False,disable_log_stats=True,
        attention_config={"backend":"TRITON_ATTN"},
        kernel_config={"moe_backend":"triton"},compilation_config={"mode":0,"cudagraph_mode":"NONE"})


def workload():
    return ["Explain briefly why lossless compression preserves every bit of model weights.",
            "计算 17 乘以 23，并说明计算过程。",
            "The quick brown fox jumps over the lazy dog. " * 24]


def preflight():
    import torch
    if torch.cuda.device_count()!=4:
        raise RuntimeError("exactly four visible CUDA devices required; operator selects currently available cards")
    command=["nvidia-smi","--query-compute-apps=pid,gpu_uuid,used_gpu_memory","--format=csv,noheader"]
    result=subprocess.run(command,capture_output=True,text=True,check=True,timeout=30)
    if result.stdout.strip():raise RuntimeError("compute processes detected; stop and coordinate shared account before this four-GPU test")
    snapshots=[]
    for i in range(4):
        if torch.cuda.get_device_name(i)!="NVIDIA A40" or torch.cuda.get_device_capability(i)!=(8,6):
            raise RuntimeError("this experiment requires four actual A40 sm86 devices")
        free,total=torch.cuda.mem_get_info(i)
        snapshots.append({"local_device":i,"name":torch.cuda.get_device_name(i),"free_bytes":free,"total_bytes":total,
                          "uuid":str(torch.cuda.get_device_properties(i).uuid),"compute_capability":list(torch.cuda.get_device_capability(i))})
        if free<35*2**30:raise RuntimeError(f"GPU {i}: require >=35 GiB free before experimental initialization")
    mem={line.split(":",1)[0]:int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")}
    if mem["MemAvailable"]<220*2**30:raise RuntimeError("require >=220 GiB currently available host RAM")
    return {"gpus":snapshots,"mem_available_bytes":mem["MemAvailable"],"compute_apps":result.stdout,
            "resource_check_note":"snapshot only, not a resource reservation"}


def run_single(checkpoint,output,mode):
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",VLLM_NO_USAGE_STATS="1",
        TOKENIZERS_PARALLELISM="false",VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",VLLM_USE_FLASHINFER_SAMPLER="0")
    from .phase_journal import Journal
    journal=Journal(output/'frontend-stages.jsonl',mode=mode,phase='correctness')
    def timed(stage,action):
        with journal.span(stage):return action()
    os.environ['FLUXMOE_PHASE_JOURNAL_DIR']=str((output/'worker-phases').resolve())
    resources=timed('resource_preflight',preflight)
    from .cuda_module_mode import module_loading_mode
    loading_mode=module_loading_mode()
    import torch
    from vllm import LLM,SamplingParams
    from .integrations.pp4 import checkpoint_guard,register_pp4_loaders
    from .engine_checks import serialize_request_output
    from .pp4_batch import generate_batch, BATCH_PROTOCOL
    register_pp4_loaders()
    identity=timed("offline_checkpoint_identity_guard",lambda:checkpoint_guard(str(checkpoint)))
    from .pp4_kv_checks import install_pp4_kv_observers, pp4_kv_status, remove_pp4_kv_observers
    result={"status":"running","mode":mode,"purpose":"real_pretrained_mixtral_pp4_correctness_only",
        "diagnostic_schema":4,"instrumented_rounds":2,"batch_protocol":BATCH_PROTOCOL,
        "checkpoint":identity,"source_id":source_id(),"engine_config":engine_config(),"workload":workload(),
        "cuda_module_loading":loading_mode,
        "diagnostic_hooks_synchronize":True,"hostname":platform.node(),"pid":os.getpid(),
        "process_environment":{k:os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES","CUDA_DEVICE_ORDER","VLLM_WORKER_MULTIPROC_METHOD",
            "NCCL_CUMEM_ENABLE","NCCL_DEBUG","NCCL_DEBUG_SUBSYS","VLLM_USE_V2_MODEL_RUNNER","CUDA_MODULE_LOADING","CUDA_MODULE_DATA_LOADING")}}
    llm=None
    observers_installed=False
    try:
        result["preflight"]=resources
        started=time.perf_counter()
        llm=timed("engine_initialize",lambda:LLM(model=str(checkpoint),tokenizer=str(checkpoint),
            load_format="fluxmoe_pp4_experimental" if mode=="paged" else "fluxmoe_pp4_resident_experimental",
            model_loader_extra_config={"experimental_pp4":True,"confirm_frozen_cta128":True,"checkpoint_format":"safetensors","cpu_fraction":0.125,"max_trace_events":10000},
            worker_extension_cls="fluxmoe.integrations.pp4.PP4WorkerExtension",**engine_config()))
        result["engine_initialize_seconds"]=time.perf_counter()-started
        result["initial_workers"]=timed("initial_workers",lambda:llm.collective_rpc("fluxmoe_status"))
        observers_installed=True
        result["kv_install"]=timed("kv_install",lambda:llm.collective_rpc("fluxmoe_kv_start"))
        result["logits_start"]=timed("logits_start",lambda:llm.collective_rpc("fluxmoe_logits_start"))
        sampling=dict(temperature=0,max_tokens=8,ignore_eos=True,logprobs=5,prompt_logprobs=5)
        result['activation_traces']=[]
        trace_enabled=os.environ.get('FLUXMOE_LAYER_TRACE')=='1'
        if trace_enabled:
            result['activation_start0']=timed('activation_install0',lambda:llm.collective_rpc('fluxmoe_activation_start',kwargs={'directory':str((output/'activation-round0').resolve()),'round_index':0}))
        outputs=timed('instrumented_batch0_API',lambda:generate_batch(llm,workload(),SamplingParams(**sampling)))
        if trace_enabled:result['activation_traces'].append(timed('activation_export0',lambda:llm.collective_rpc('fluxmoe_activation_finish')))
        result["sampling"]=sampling
        result["requests"]=[serialize_request_output(x) for x in outputs]
        # A second identical batch exercises slot reuse with a bounded 17MiB
        # cache. Coverage is checked from actual writes, never inferred.
        if trace_enabled:
            result['activation_start1']=timed('activation_install1',lambda:llm.collective_rpc('fluxmoe_activation_start',kwargs={'directory':str((output/'activation-round1').resolve()),'round_index':1}))
        repeated=timed('instrumented_batch1_API',lambda:generate_batch(llm,workload(),SamplingParams(**sampling)))
        if trace_enabled:result['activation_traces'].append(timed('activation_export1',lambda:llm.collective_rpc('fluxmoe_activation_finish')))
        result["repeat_requests"]=[serialize_request_output(x) for x in repeated]
        result["kv_evidence"]=timed("kv_evidence",lambda:llm.collective_rpc("fluxmoe_kv_status"))
        result["kv_reference_samples"]=timed("kv_reference_samples",lambda:llm.collective_rpc("fluxmoe_kv_export",kwargs={"directory":str(output.resolve())}))
        result["kv_remove"]=timed("kv_remove",lambda:llm.collective_rpc("fluxmoe_kv_finish"))
        observers_installed=False
        result["logits"]=timed("logits",lambda:llm.collective_rpc("fluxmoe_logits_finish",kwargs={"directory":str(output.resolve())}))
        # The diagnostic hooks may synchronize; verify the same requests after
        # removing all KV/logit hooks, outside any performance measurement.
        materialization_enabled=os.environ.get('FLUXMOE_MATERIALIZATION_TRACE')=='1'
        if materialization_enabled:
            result['isolated_materialization']=[]
            for target_pp_rank in range(4):
                result['isolated_materialization'].append(timed('isolated_backend_probe_rank'+str(target_pp_rank),
                    lambda target=target_pp_rank:llm.collective_rpc('fluxmoe_materialization_probe',kwargs={'target_pp_rank':target})))
            result['materialization_window_begin']=timed('materialization_window_begin',lambda:llm.collective_rpc('fluxmoe_materialization_mark'))
        uninstrumented=timed("uninstrumented_replay_API",lambda:generate_batch(llm,workload(),SamplingParams(**sampling)))
        if materialization_enabled:
            result['materialization_window_end']=timed('materialization_window_end',lambda:llm.collective_rpc('fluxmoe_materialization_mark'))
        result["uninstrumented_requests"]=[serialize_request_output(x) for x in uninstrumented]
        result["final_workers"]=timed("final_workers",lambda:llm.collective_rpc("fluxmoe_status",kwargs={"include_trace":True}))
        result["interrupted_cleanup"]=timed("interrupted_cleanup",lambda:llm.collective_rpc("fluxmoe_interrupted_cleanup_probe"))
        result["status"]="completed"
    except BaseException as exc:
        result.update(status="failed",error=repr(exc),traceback=traceback.format_exc())
    finally:
        if llm is not None:
            try:result['activation_cleanup']=timed('activation_cleanup',lambda:llm.collective_rpc('fluxmoe_activation_abort'))
            except BaseException as exc:result.update(status='failed',activation_cleanup_error=repr(exc))
            if observers_installed:
                try:result["kv_remove_on_failure"]=timed("kv_remove_on_failure",lambda:llm.collective_rpc("fluxmoe_kv_finish"))
                except BaseException as exc:result.update(status="failed",kv_remove_error=repr(exc))
            try:result["logits_cleanup"]=timed("logits_cleanup",lambda:llm.collective_rpc("fluxmoe_logits_abort"))
            except BaseException as exc:result.update(status="failed",logits_cleanup_error=repr(exc))
            for label,action in (("teardown",lambda:llm.collective_rpc("fluxmoe_close")),
                                 ("shutdown",lambda:llm.llm_engine.engine_core.shutdown())):
                try:result[label]=timed(label,action)
                except BaseException as exc:result.update(status="failed",**{label+"_error":repr(exc)})
        journal.close()
        result['phase_journal_sha256']=hashlib.sha256((output/'frontend-stages.jsonl').read_bytes()).hexdigest()
        write(output/"run.json",result)
    if result["status"]!="completed":raise RuntimeError("experimental PP4 failed; retain output/run.json")


def request_replay_check(left,right):
    errors=[];maximum=0.0;values=0
    if len(left)!=len(workload()) or len(right)!=len(workload()):
        errors.append("incomplete request batch")
    for index,(a,b) in enumerate(zip(left,right)):
        for key in ("prompt_token_ids","token_ids","finish_reason","stop_reason"):
            if a.get(key)!=b.get(key):errors.append(f"request {index}: {key} mismatch")
        for row in (a,b):
            if row.get("finished") is not True or row.get("finish_reason")!="length" or len(row.get("token_ids",[]))!=8:
                errors.append(f"request {index}: unfinished or wrong output budget")
            for key in ("prompt_token_ids","token_ids"):
                if not row.get(key) or any(type(x)is not int or x<0 for x in row[key]):
                    errors.append(f"request {index}: invalid token IDs")
        for key,tokens in (("logprobs","token_ids"),("prompt_logprobs","prompt_token_ids")):
            x,y=a.get(key),b.get(key)
            if not isinstance(x,list) or not isinstance(y,list) or len(x)!=len(a.get(tokens,[])) or len(y)!=len(b.get(tokens,[])) or len(x)!=len(y):
                errors.append(f"request {index}: missing/invalid {key}");continue
            for position,(u,v) in enumerate(zip(x,y)):
                if key=="prompt_logprobs" and position==0 and u is None and v is None:continue
                if type(u)not in(int,float)or type(v)not in(int,float)or not math.isfinite(u)or not math.isfinite(v):
                    errors.append(f"request {index}: nonfinite/missing {key}");continue
                err=abs(u-v);maximum=max(maximum,err);values+=1
                if err>1e-5+1e-5*abs(u):errors.append(f"request {index}: {key} outside fixed tolerance")
    return dict(status="failed"if errors else"passed",errors=errors,max_logprob_abs_error=maximum,compared_logprobs=values)


def compare(directory, *, announce=True):
    import numpy as np
    from .pp4_batch import BATCH_PROTOCOL
    runs=[json.loads((directory/m/"run.json").read_text()) for m in ("resident","paged")]
    errors=[];maximum=0.0;compared=0
    kv_audits={};replays={}
    from .pp4_kv_checks import audit_pp4_kv
    for field in ("checkpoint","source_id","engine_config","workload","sampling","hostname","process_environment"):
        if runs[0].get(field)!=runs[1].get(field):errors.append("A/B mismatch: "+field)
    for mode,run in zip(("resident","paged"),runs):
        if run.get("diagnostic_schema")!=4 or run.get("batch_protocol")!=BATCH_PROTOCOL or run.get("instrumented_rounds")!=2 or run.get("engine_config")!=engine_config():
            errors.append(mode+": incomplete/changed all-layer KV diagnostic protocol")
        kv_audits[mode]=audit_pp4_kv(run.get("kv_evidence",[]),run.get("initial_workers",[]),run.get("final_workers",[]))
        errors.extend(mode+": "+error for error in kv_audits[mode]["errors"])
        from .pp4_reference_audit import audit_reference_samples
        kv_audits[mode]['raw_reference_samples']=audit_reference_samples(directory/mode,run)
        errors.extend(mode+": "+error for error in kv_audits[mode]['raw_reference_samples']['errors'])
        replays[mode]={}
        for key in ("repeat_requests","uninstrumented_requests"):
            check=request_replay_check(run.get("requests",[]),run.get(key,[]));replays[mode][key]=check
            errors.extend(mode+" "+key+": "+error for error in check["errors"])
        if run.get("status")!="completed":errors.append(mode+": run incomplete")
        workers=run.get("final_workers",[])
        if len(workers)!=4:errors.append(mode+": missing workers")
        seen=[]
        for worker in workers:
            loading=worker["loading"]
            if not loading.get("checkpoint_experts_bitwise_verified"):errors.append(mode+": independent checkpoint expert hashes unverified")
            rank=loading["topology"]["pp_rank"]
            mapping=loading["mapping"]
            if [x["global_layer"] for x in mapping]!=list(range(rank*8,(rank+1)*8)):
                errors.append(mode+": wrong stage/global layer map")
            seen.extend(x["global_layer"] for x in mapping)
            forwards=worker.get("forward_counts",{})
            if forwards.get("started",0)<=0 or forwards.get("started")!=forwards.get("completed") or forwards.get("failed",0):
                errors.append(mode+": missing/failed forwards")
            if mode=="paged":
                counts=worker.get("pager_counters",{})
                if counts.get("decode_launches",0)<=0 or counts.get("h2d_copies",0)<=0:errors.append(mode+": expected decode/H2D path missing")
                memory=worker.get("pager_memory",{})
                if memory.get("preparation_backend")!="native":errors.append(mode+": native preparation missing")
                if any(x!=0 for x in memory.get("stream_priorities",{}).values()):errors.append(mode+": unequal/nonzero stream priority")
        if sorted(seen)!=list(range(32)):errors.append(mode+": not exactly 32 global decoder layers")
        if len(run.get("teardown",[]))!=4 or not all(x.get("closed") for x in run.get("teardown",[])):
            errors.append(mode+": missing clean teardown")
    # Exact storage hashes after independent checkpoint loading on both sides.
    def weights(run):
        return sorted([row for w in run.get("initial_workers",[]) for row in w["loading"]["expert_weights"]],key=lambda x:x["layer"])
    if len(weights(runs[0]))!=32 or weights(runs[0])!=weights(runs[1]):errors.append("resident/paged loaded expert hashes differ/incomplete")
    def kv_budgets(run):
        return {w["loading"]["topology"]["pp_rank"]:{k:w.get("kv_cache",{}).get(k)for k in("num_blocks","tensor_bytes")}for w in run.get("initial_workers",[])}
    if kv_budgets(runs[0])!=kv_budgets(runs[1]):errors.append("rank-local KV budgets differ between resident/paged")
    for mode,run in zip(("resident","paged"),runs):
        for worker in run.get("initial_workers",[]):
            size=worker.get("kv_cache",{}).get("tensor_bytes")
            if type(size)is not int or not 0<size<=engine_config()["kv_cache_memory_bytes"]:
                errors.append(mode+": KV allocation outside explicit per-rank budget")
    cross_requests=request_replay_check(runs[0].get("requests",[]),runs[1].get("requests",[]))
    errors.extend("resident/paged: "+error for error in cross_requests["errors"])
    a,b=runs
    if len(a.get("requests",[]))!=len(workload()) or len(b.get("requests",[]))!=len(workload()):errors.append("request count incomplete")
    for left,right in zip(a.get("requests",[]),b.get("requests",[])):
        for key in ("prompt_token_ids","token_ids","finish_reason","stop_reason"):
            if left[key]!=right[key]:errors.append("request mismatch "+key)
        if not left.get("finished") or not right.get("finished") or len(left.get("token_ids",[]))!=8:errors.append("request unfinished")
    archives=[]
    for mode,run in zip(("resident","paged"),runs):
        rows=[x for x in run.get("logits",[]) if x.get("active")]
        if len(rows)!=1 or rows[0].get("pp_rank")!=3:
            errors.append(mode+": exactly last PP stage must capture logits");continue
        info=rows[0];path=directory/mode/Path(info["filename"]).name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=info["sha256"]:errors.append(mode+": logits file changed")
        archives.append(np.load(path,allow_pickle=False))
    if len(archives)==2:
        if archives[0].files!=archives[1].files or not archives[0].files:errors.append("logits call sequence mismatch/empty")
        for key in set(archives[0].files)&set(archives[1].files):
            x,y=archives[0][key],archives[1][key]
            if x.shape!=y.shape or x.ndim!=2 or x.shape[-1]!=32000 or x.size==0:errors.append("logit dimensions differ/empty");continue
            if not np.isfinite(x).all() or not np.isfinite(y).all():errors.append("nonfinite logits");continue
            err=np.abs(x-y);maximum=max(maximum,float(err.max()));compared+=x.size
            if not np.allclose(x,y,atol=1e-5,rtol=1e-5):errors.append("full-vocabulary logits differ: "+key)
    if compared==0:errors.append("no full-vocabulary logits compared")
    report={"status":"passed" if not errors else "failed","scope":"PP4 full-logits and all32layer KV original-input history diagnostics; target GPU execution/memory/lifecycle validation still required",
        "errors":errors,"full_logits_values_compared":compared,"max_logit_abs_error":maximum,
        "kv_audits":kv_audits,"request_replays":replays,"cross_requests":cross_requests,
        "atol":1e-5,"rtol":1e-5,"formal_performance_allowed":False,"source_id":source_id()}
    write(directory/"comparison.json",report)
    if errors:raise RuntimeError("PP4 comparison failed; see comparison.json")
    if announce:print("PP4_LOGITS_AND_ALL_LAYER_KV_DIAGNOSTICS_PASSED; unprofiled performance gate still closed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mode",choices=("resident","paged"))
    parser.add_argument("--phase",choices=("cpu-preflight","correctness"),default="correctness")
    parser.add_argument("--confirm-frozen-cta128",action="store_true",help="acknowledge frozen K1 packed binary uses CTA128, not a new CTA64 variant")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    if args.phase=="cpu-preflight":
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CUDA_VISIBLE_DEVICES="")
        from .integrations.pp4 import checkpoint_guard,verify_vllm_source_contract
        report={"checkpoint":checkpoint_guard(str(args.checkpoint)),"vllm_source_contract":verify_vllm_source_contract(),
                "source_id":source_id(),"gpu_operations":0,"experimental_gpu_path_validated":False,
                "cta_note":"frozen K1 is CTA128; correctness needs explicit --confirm-frozen-cta128"}
        write(args.output/"cpu-preflight.json",report)
        print("PP4_CPU_PREFLIGHT_PASSED; no GPU experiment started")
        return
    if not args.confirm_frozen_cta128:
        raise RuntimeError("frozen K1 is CTA128; resolve user CTA64 constraint before --confirm-frozen-cta128")
    if args.mode:
        run_single(args.checkpoint,args.output,args.mode);return
    for mode in ("resident","paged"):
        command=[sys.executable,"-B","-m","fluxmoe.pp4_validation","--checkpoint",str(args.checkpoint.resolve()),"--output",str(args.output/mode),"--mode",mode,"--confirm-frozen-cta128"]
        with (args.output/(mode+".log")).open("x") as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=4*60*60)
        write(args.output/(mode+".process.json"),{"command":command,"exit_code":result.returncode})
        if result.returncode:raise RuntimeError(mode+" failed; stop before remaining A/B stages")
    compare(args.output)

if __name__=="__main__":main()
