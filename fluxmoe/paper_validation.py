"""TP2/EP2 real Mixtral correctness and Figure6 diagnostic target entry.

No GPU work on import/--help. A parent supervisor must create this job's own
PGID/SID; no SSH, downloads, installs, or global configuration changes.
"""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
from .hybrid_contract import *

def engine_config(batch=3,max_len=512,kv_bytes=17*2**20):
 kv_geometry(max_len,kv_bytes)
 return dict(dtype='bfloat16',tensor_parallel_size=2,pipeline_parallel_size=2,enable_expert_parallel=True,
  expert_placement_strategy='linear',enable_batch_sharded_sampling=False,distributed_executor_backend='mp',
  enforce_eager=True,seed=27415,max_model_len=max_len,max_num_seqs=batch,max_num_batched_tokens=max(128,batch),
  enable_chunked_prefill=True,enable_prefix_caching=False,kv_cache_memory_bytes=kv_bytes,gpu_memory_utilization=.90,block_size=16,
  async_scheduling=False,disable_log_stats=True,attention_config=dict(backend='TRITON_ATTN'),kernel_config=dict(moe_backend='triton'),
  compilation_config=dict(mode=0,cudagraph_mode='NONE',pass_config=dict(enable_sp=False)))

def workload():
 return ['Explain briefly why lossless compression preserves every bit of model weights.',
         '计算 17 乘以 23，并说明计算过程。','The quick brown fox jumps over the lazy dog. '*24]

def runtime_libraries():
 from .paper_native import verify_libraries
 return verify_libraries()

def run_single(checkpoint,output,mode,purpose='correctness',gate_path=None,activation=False,batch=3,max_len=512,kv_bytes=17*2**20,output_tokens=8,workload_path=None,workload_sha=None,max_seconds=2700):
 output.mkdir(exist_ok=False);result=dict(status='running',mode=mode,purpose=purpose,source_id=source_id(),pid=os.getpid(),started_unix=time.time(),formal_performance_allowed=False,activation_enabled=activation)
 llm=None;journal=None;guard=None;kv_active=False;collector_active=False
 try:
  from .phase_journal import Journal
  journal=Journal(output/'frontend-stages.jsonl',mode=mode,purpose=purpose)
  def timed(stage,fn):
   with journal.span(stage):return fn()
  require(purpose=='correctness','paper dynamic candidate has no formal performance gate; correctness only')
  os.environ['FLUXMOE_ENABLE_PAPER_DYNAMIC']='1'
  from .paper_signals import ensure_install
  ensure_install()
  signal_dir=output/'paper-signals';signal_dir.mkdir();os.environ['FLUXMOE_PAPER_SIGNAL_DIR']=str(signal_dir.resolve())
  result['paper_policy_plan']=read(os.environ['FLUXMOE_PAPER_PLANS'])
  require(os.getpid()==os.getpgrp()==os.getsid(0),'launch through the bounded supervisor in a dedicated PGID/SID')
  os.environ.update(FLUXMOE_ENABLE_TP2_PP2_EP2='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',TOKENIZERS_PARALLELISM='false',
   VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_USE_FLASHINFER_SAMPLER='0',
   VLLM_USE_V2_MODEL_RUNNER='1',FLUXMOE_PHASE_JOURNAL_DIR=str((output/'worker-phases').resolve()))
  require(os.environ.get('NCCL_CUMEM_ENABLE')=='0'and os.environ.get('CUDA_MODULE_LOADING')=='EAGER','job compatibility environment must be frozen on both sides')
  require(not any(os.environ.get(k)for k in('LD_PRELOAD','CUDA_INJECTION64_PATH','FLUXMOE_MATERIALIZATION_TRACE','FLUXMOE_LAYER_TRACE')),'profiler/other diagnostic injection unsupported')
  require(os.environ.get('CUDA_LAUNCH_BLOCKING')in(None,'','0'),'blocking launches unsupported')
  from .four_gpu_guard import FourGPUGuard
  guard=FourGPUGuard(output/'resources.jsonl',max_seconds=max_seconds);timed('resource_preflight_and_lock',guard.start)
  libraries=timed('native_artifact_verification',runtime_libraries)
  import torch
  require(torch.cuda.device_count()==4 and all(torch.cuda.get_device_name(i)=='NVIDIA A40'and torch.cuda.get_device_capability(i)==(8,6)for i in range(4)),'four selected A40 sm86 devices required')
  from .integrations.tp2pp2ep2 import register_tp2pp2ep2_loaders,checkpoint_guard,verify_source,resident_capacity
  from .ep2_batch import generate_aligned_batch,BATCH_PROTOCOL
  from .engine_checks import serialize_request_output
  from vllm import LLM,SamplingParams
  require(1<=batch<=256 and 2<=output_tokens<=4096 and 512<=max_len<=32768 and kv_bytes>0 and 1<=max_seconds<=86400,'invalid bounded engine/workload budget')
  cfg=engine_config(batch,max_len,kv_bytes);result['KV_geometry_preflight']=kv_geometry(max_len,kv_bytes)
  identity=timed('checkpoint_identity',lambda:checkpoint_guard(checkpoint));contract=verify_source()
  from tokenizers import Tokenizer
  manifest=read(checkpoint/'download_manifest.json');token_path=checkpoint/'tokenizer.json'
  require(sha(token_path)==manifest['files']['tokenizer.json']['sha256'],'pinned tokenizer changed')
  tokenizer=Tokenizer.from_file(str(token_path))
  if workload_path is None:inputs=workload()
  else:
   require(workload_sha is not None and sha(workload_path)==workload_sha,'explicit offline workload SHA256 required')
   data=read(workload_path);inputs=data['prompts']if isinstance(data,dict)else data
  require(inputs and len(inputs)<=4096,'bounded nonempty offline prompt set required')
  prompts=[dict(prompt_token_ids=list(tokenizer.encode(p).ids))if isinstance(p,str)else p for p in inputs]
  require(all(set(p)=={'prompt_token_ids'}and len(p['prompt_token_ids'])+output_tokens<=max_len for p in prompts),'prompt+output exceeds declared context or unsupported prompt form')
  for prompt in prompts:prompt_hash(prompt['prompt_token_ids'])
  if workload_path is None:require([len(p['prompt_token_ids'])for p in prompts]==[16,22,290],'fixed real tokenizer/workload changed')
  if purpose=='figure6':require(len(prompts)>=batch,'insufficient requests to evaluate configured batch; no Bcfg-as-Bact substitution')
  result.update(token_prompts=prompts,output_tokens=output_tokens,selected_GPUs=os.environ['CUDA_VISIBLE_DEVICES'],workload_sha256=sha(workload_path)if workload_path else'fixed-pinned-three-prompt-v1',max_wall_seconds=max_seconds)

  if mode=='resident':
   estimates=[resident_capacity(*torch.cuda.mem_get_info(i),cfg['gpu_memory_utilization'],cfg['kv_cache_memory_bytes'])for i in range(4)]
   result['resident_capacity_preflight']=estimates
   require(all(e['feasible']for e in estimates),'RESIDENT_CAPACITY_UNSUPPORTED: true resident cannot fit declared budget; no fallback')
  register_tp2pp2ep2_loaders();sampling=dict(temperature=0,max_tokens=output_tokens,ignore_eos=True)
  if purpose=='correctness':sampling.update(logprobs=5,prompt_logprobs=5)
  result.update(engine_config=cfg,checkpoint=identity,libraries=libraries,vllm_source_contract=contract,batch_protocol=BATCH_PROTOCOL,
    sampling=sampling,source_id=source_id(),bootstrap_requires_resident_model=False,
    reference_scope='true all-expert resident'if mode=='resident'else'paper mixed residency, K1 packed CTA128, CI16/AG.25',
    tolerances=dict(logits_atol=ATOL,logits_rtol=RTOL,attention_atol=ATTENTION_ATOL,attention_rtol=ATTENTION_RTOL,KV='bitwise'))
  llm=timed('engine_initialize',lambda:LLM(model=str(checkpoint),tokenizer=str(checkpoint),load_format={'paper':'fluxmoe_tp2pp2ep2_paper','resident':'fluxmoe_tp2pp2ep2_resident'}[mode],
    model_loader_extra_config=dict(experimental_tp2pp2ep2=True,confirm_CTA128=True,max_trace_events=0),worker_extension_cls='fluxmoe.integrations.tp2pp2ep2.TP2PP2EP2WorkerExtension',**cfg))
  result['paper_bridge_install']=timed('paper_authoritative_scheduler_bridge_install',lambda:llm.collective_rpc('fluxmoe_paper_install'))
  result['initial_workers']=timed('initial_workers',lambda:llm.collective_rpc('fluxmoe_ep2_status'))
  if purpose=='correctness':
   timed('KV_install',lambda:llm.collective_rpc('fluxmoe_ep2_kv_start'));kv_active=True
  if purpose!='measurement':
   timed('collector_install',lambda:llm.collective_rpc('fluxmoe_ep2_trace_start',kwargs=dict(directory=str((output/'capture').resolve()),mode=purpose)));collector_active=True
  result['rounds']=[];result['activation_traces']=[];result['controlled_transitions']=[]
  result['controlled_actuation_suspended']=os.environ.get('FLUXMOE_PAPER_CONTROLLED_TRANSITIONS')=='1'
  for r in range(2):
   if result['controlled_actuation_suspended']:
    result['controlled_transitions'].append(timed('controlled_transition_before_round'+str(r),lambda r=r:llm.collective_rpc('fluxmoe_paper_controlled_transition',kwargs=dict(action='offload'if r==0 else'restore'))))
   if activation:
    timed('activation_install'+str(r),lambda r=r:llm.collective_rpc('fluxmoe_ep2_activation_start',kwargs=dict(directory=str((output/f'activation-round{r}').resolve()),round_index=r)))
   before=timed('pre_batch_all_rank_fence',lambda:llm.collective_rpc('fluxmoe_ep2_fence'))
   require(sorted(x['global_rank']for x in before)==list(range(4))and all(x['all_local_streams_completed']and x['PP_send_handles_remaining']==0 for x in before),'all4ranks/PP sends must fence')
   started=time.perf_counter()
   outputs,admission=generate_aligned_batch(llm,prompts,SamplingParams(**sampling),r,
      (lambda rid,rows:None)if purpose=='measurement'else(lambda rid,rows:llm.collective_rpc('fluxmoe_ep2_round_begin',kwargs=dict(round_id=rid,requests=rows))),phase_recorder=journal)
   api_end=time.perf_counter();after=llm.collective_rpc('fluxmoe_ep2_fence');ended=time.perf_counter()
   require(sorted(x['global_rank']for x in after)==list(range(4))and all(x['all_local_streams_completed']and x['PP_send_handles_remaining']==0 for x in after),'incomplete4rank/PP send completion')
   trace_progress=llm.collective_rpc('fluxmoe_ep2_round_end')if purpose!='measurement'else[]
   serialized=[serialize_request_output(x)for x in outputs]
   if activation:result['activation_traces'].append(timed('activation_export'+str(r),lambda:llm.collective_rpc('fluxmoe_ep2_activation_finish')))
   result['rounds'].append(dict(round=r,admission=admission,requests=serialized,worker_progress=trace_progress,
      offline_batch_API_seconds=api_end-started,all_rank_completed_seconds=ended-started,post_batch_completion_fence_seconds=ended-api_end))
   guard.check()
  if purpose!='measurement':
   result['capture']=timed('collector_export_and_completion_fence',lambda:llm.collective_rpc('fluxmoe_ep2_trace_finish'));collector_active=False
  if kv_active:
   result['KV_evidence']=timed('KV_reference_export_remove',lambda:llm.collective_rpc('fluxmoe_ep2_kv_finish',kwargs=dict(directory=str(output.resolve()))));kv_active=False
   result['kv_reference_samples']=[row['reference']for row in result['KV_evidence']]
  # Same IDs/tokens sampled after all numeric collector/activation/KV hooks removed.
  clean,admission=timed('all_numeric_hooks_removed_replay',lambda:generate_aligned_batch(llm,prompts,SamplingParams(**sampling),'clean',lambda *_:None,phase_recorder=journal))
  timed('clean_replay_all_rank_completion',lambda:llm.collective_rpc('fluxmoe_ep2_fence'))
  result['uninstrumented_requests']=[serialize_request_output(x)for x in clean];result['clean_admission']=admission
  if purpose=='correctness':
   performance_sampling=dict(temperature=0,max_tokens=output_tokens,ignore_eos=True)
   plain,_=timed('no_hooks_actual_measurement_sampler_replay',lambda:generate_aligned_batch(llm,prompts,SamplingParams(**performance_sampling),'measurement-sampler-clean',lambda *_:None,phase_recorder=journal))
   result['performance_sampling']=performance_sampling
   result['performance_sampling_requests']=[serialize_request_output(x)for x in plain]
   timed('measurement_sampler_replay_all_rank_completion',lambda:llm.collective_rpc('fluxmoe_ep2_fence'))
  result['source_checks']=llm.collective_rpc('fluxmoe_ep2_validate_sources')
  result['final_workers']=llm.collective_rpc('fluxmoe_ep2_status')
  if purpose!='measurement':result['interrupted_cleanup']=timed('owned_terminal_acquire_cleanup_probe',lambda:llm.collective_rpc('fluxmoe_ep2_interrupt_probe'))
  result['status']='completed'
 except BaseException as exc:result.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
 finally:
  if llm is not None:
   for name,fn in [('activation_abort',lambda:llm.collective_rpc('fluxmoe_ep2_activation_finish',kwargs=dict(failed=True))),
      ('collector_abort',lambda:llm.collective_rpc('fluxmoe_ep2_trace_finish',kwargs=dict(failed=True))),
      ('teardown',lambda:llm.collective_rpc('fluxmoe_ep2_close')),('shutdown',lambda:llm.llm_engine.engine_core.shutdown())]:
    try:result[name]=timed(name,fn)
    except BaseException as exc:result.update(status='failed',**{name+'_error':repr(exc)})
  if guard is not None:
   try:
    guard.stop();guard.check()
   except BaseException as exc:result.update(status='failed',resource_guard_error=repr(exc))
  if journal is not None:journal.close()
  result['finished_unix']=time.time()
  save(output/'run.json',result)
 require(result['status']=='completed','TP2/EP2 failed; preserve run.json and all logs')
 print('TP2_EP2_'+purpose.upper()+'_PROCESS_COMPLETED')

def main():
 p=argparse.ArgumentParser()
 for name in('checkpoint','output'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--mode',choices=('resident','paper'),required=True);p.add_argument('--purpose',choices=('correctness',),default='correctness')
 p.add_argument('--activation-trace',action='store_true')
 p.add_argument('--batch-size',type=int,default=3);p.add_argument('--max-model-len',type=int,default=512);p.add_argument('--kv-cache-bytes',type=int,default=17*2**20);p.add_argument('--output-tokens',type=int,default=8)
 p.add_argument('--workload-json',type=Path);p.add_argument('--workload-sha256');p.add_argument('--max-wall-seconds',type=int,default=2700);a=p.parse_args()
 run_single(a.checkpoint,a.output,a.mode,a.purpose,None,a.activation_trace,a.batch_size,a.max_model_len,a.kv_cache_bytes,a.output_tokens,a.workload_json,a.workload_sha256,a.max_wall_seconds)
if __name__=='__main__':main()

