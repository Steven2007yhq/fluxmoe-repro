"""Real CPU-staged Mixtral TP2/PP2/EP2 loader and worker extension candidate.

No guards removed from the legacy PP4/single-rank paths. Import alone performs
no registration; target parent/worker must explicitly enable this candidate.
"""
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from ..hybrid_contract import *
from .vllm import VllmPagedAdapter,validate_weight_layout

_REGISTERED=False

def inspect_ep2_runner(runner,rank):
 routed=getattr(runner,'routed_experts',None);require(routed is not None,'MoERunner.routed_experts required')
 method=getattr(routed,'quant_method',None)
 require(type(method).__name__=='UnquantizedFusedMoEMethod'and routed.quant_config is None,'unquantized method required')
 require(getattr(getattr(method,'unquantized_backend',None),'name',None)=='TRITON'and method.moe_kernel is not None,'postprocessed unshuffled Triton required')
 moe=runner.moe_config;p=moe.moe_parallel_config
 for name,value in dict(tp_size=1,tp_rank=0,ep_size=2,ep_rank=rank,dp_size=1,pcp_size=1,sp_size=1).items():require(getattr(p,name,None)==value,'expert internal parallel config differs: '+name)
 require(p.use_ep and not p.is_sequence_parallel and not p.use_all2all_kernels and not p.enable_eplb,'only TP-driven EP2 with replicated input/TP reduction supported')
 require(not getattr(moe,'skip_final_all_reduce',False),'MoE output reduction cannot be skipped')
 for name in ('enable_dbo',):require(not getattr(runner,name,False),'unsupported '+name)
 for name in ('_shared_experts','routed_input_transform','routed_output_transform'):require(getattr(runner,name,None)is None,'unsupported '+name)
 require(not getattr(moe,'is_lora_enabled',False)and not getattr(moe,'has_bias',False),'LoRA/bias unsupported')
 require(getattr(getattr(routed,'activation',None),'value',None)=='silu','SwiGLU only')
 shape=validate_weight_layout(routed.w13_weight,routed.w2_weight)
 require(shape==(4,4096,14336),'each EP rank must own4 FULL expert tensors, not TP-sharded experts')
 expected=[-1]*8
 for local,global_id in enumerate(placement(rank)['experts']):expected[global_id]=local
 require(routed.local_num_experts==4 and routed.expert_placement_strategy=='linear','expert ownership differs')
 require(routed.expert_map is not None and routed.expert_map.detach().cpu().tolist()==expected,'actual global-to-local expert map differs')
 return dict(experts=4,hidden=4096,intermediate=14336,tp=2,ep=2,expert_internal_tp=1,ep_rank=rank,global_experts=placement(rank)['experts'],expert_map=expected,backend='TRITON',layer_name=runner.layer_name)

class EP2PagedAdapter(VllmPagedAdapter):
 def __init__(self,runners,pager,rank,original_cpu_weights):
  require(original_cpu_weights is not None,'CPU-staged originals required; no full-GPU bootstrap')
  self.ep_rank=rank
  super().__init__(runners,pager,original_cpu_weights,bind_from_cpu=True)
 def _inspect_runner(self,runner):return inspect_ep2_runner(runner,self.ep_rank)
 def summary(self):
  result=super().summary();result.update(adapter='vllm0.29 TP2/PP2/EP2 candidate',expert_internal_tp=1);return result

class Controller:
 def __init__(self,model,mode,report,adapter=None,pager=None):
  self.model=model;self.mode=mode;self.loading_report=report;self.adapter=adapter;self.pager=pager;self.closed=False
  self._executing=False;self.context=None;self.counts=dict(started=0,completed=0,failed=0);self.handles=[]
  try:
   self.handles.append(model.register_forward_pre_hook(self.before,with_kwargs=True))
   self.handles.append(model.register_forward_hook(self.after,with_kwargs=True,always_call=True))
  except BaseException:
   for h in self.handles:h.remove()
   raise
 def before(self,module,args,kwargs):
  import torch
  require(not self.closed and not self._executing,'closed/reentrant model');require(torch.cuda.current_stream().priority==0,'equal priority compute required')
  self._executing=True;self.counts['started']+=1
  try:
   if self.adapter is not None:
    context=self.adapter.iteration();context.__enter__();self.context=context
  except BaseException:self._executing=False;self.counts['failed']+=1;raise
 def after(self,module,args,kwargs,output):
  if not self._executing:return
  exception=sys.exc_info()
  try:
   if self.context is not None:
    context,self.context=self.context,None;context.__exit__(*exception)
   if output is None:raise RuntimeError('root forward returned no tensor')
   self.counts['failed'if exception[0]else'completed']+=1
  except BaseException:self.counts['failed']+=1;raise
  finally:self._executing=False
 def status(self,include_trace=False):
  d=dict(mode=self.mode,loading=self.loading_report,closed=self.closed,forward_counts=dict(self.counts))
  if self.pager is not None and not self.closed:
   d.update(pager_memory=self.pager.memory(),pager_counters=self.pager.counters)
   if include_trace:d['pager_trace']=self.pager.trace()
  return d
 def close(self):
  if self.closed:return
  require(not self._executing,'cannot close executing model')
  errors=[]
  for h in self.handles:
   try:h.remove()
   except BaseException as exc:errors.append('root hook: '+repr(exc))
  self.handles=[]
  for name,action in [('adapter',lambda:self.adapter.detach(restore_to_device=False)if self.adapter is not None else None),('pager',lambda:self.pager.close()if self.pager is not None else None)]:
   try:action()
   except BaseException as exc:errors.append(name+': '+repr(exc))
  if hasattr(self,'diagnostic_file'):
   import faulthandler
   faulthandler.cancel_dump_traceback_later();self.diagnostic_file.close();del self.diagnostic_file
  self.closed=not errors;require(not errors,'controller cleanup failed: '+str(errors))

def checkpoint_guard(path):
 path=Path(path);require(path.is_dir(),'local checkpoint only; no network fallback')
 d=read(path/'download_manifest.json');require(d['repo_id']==MODEL and d['revision']==REVISION and d['status']in('downloaded_verified','offline_import_verified'),'offline pinned checkpoint required')
 index=read(path/'model.safetensors.index.json')['weight_map'];require(len(index)==995 and set(index.values())=={f'model-{i:05d}-of-00019.safetensors'for i in range(1,20)},'full995tensor/19shard index required')
 for name in set(index.values()):require((path/name).is_file()and (path/name).stat().st_size==d['files'][name]['bytes'],'missing/partial checkpoint shard')
 return dict(repo_id=MODEL,revision=REVISION,manifest_sha256=sha(path/'download_manifest.json'),full_SHA256_source='completed offline import; load-time manifest/size guard')

def rank_runners(model,global_rank):
 spec=rank_spec(global_rank);wanted=spec['layers']
 require((model.model.start_layer,model.model.end_layer)==(wanted[0],wanted[-1]+1),'actual16layer PP partition differs')
 runners=[];mapping=[]
 for local,layer in enumerate(wanted):
  found=[m for m in model.model.layers[layer].modules()if type(m).__name__=='MoERunner'and hasattr(m,'routed_experts')]
  require(len(found)==1,'one MoERunner per owned global layer required');r=found[0]
  match=re.search(r'\.layers\.(\d+)\.block_sparse_moe(?:\.|$)',r.layer_name)
  require(match is not None and int(match[1])==layer,'global runner layer identity differs')
  runners.append(r);mapping.append(dict(pager_local_layer=local,global_layer=layer,global_rank=global_rank,tp_rank=spec['tp_rank'],pp_rank=spec['pp_rank'],ep_rank=spec['ep_rank'],global_experts=placement(global_rank)['experts']))
 require(len({id(r)for r in runners})==16,'shared runner objects unsupported');return runners,mapping

def verify_source():
 import importlib.metadata
 require(importlib.metadata.version('vllm').split('+')[0]=='0.29.0','vLLM0.29.0 required; no dependency updates')
 spec=importlib.util.find_spec('vllm');require(spec and spec.origin,'vLLM source missing')
 root=Path(spec.origin).parent;contract=read(Path(__file__).resolve().parent.parent/'tp2pp2ep2_source_contract.json')
 for name,digest in contract['files'].items():require(sha(root/name)==digest,'installed vLLM source differs: '+name)
 return contract

def resident_estimate():
 expert=16*4*3*14336*4096*2
 dense=16*((2048+512+512)*4096*2+4096*2048*2+8*4096*2+2*4096*2)+2*16000*4096*2+4096*2
 return expert+dense

def resident_capacity(free,total,util,kv_bytes):
 raw=resident_estimate();reserve=2*2**30+kv_bytes
 return dict(feasible=raw+reserve<=min(free,int(total*util)),rank_weight_bytes=raw,reserve_bytes=reserve,free_bytes=free,
    configured_budget_bytes=int(total*util),note='true resident does not silently fall back to streaming/CPU reference')

def register_tp2pp2ep2_loaders():
 global _REGISTERED
 if _REGISTERED:return
 from vllm.model_executor.model_loader import register_model_loader
 from vllm.model_executor.model_loader.base_loader import BaseModelLoader
 from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
 class Loader(BaseModelLoader):
  mode='paged'
  def __init__(self,load_config):
   super().__init__(load_config);extra=dict(load_config.model_loader_extra_config or {})
   require(extra.pop('experimental_tp2pp2ep2',False)is True and extra.pop('confirm_CTA128',False)is True,'explicit candidate/CTA128 options required')
   self.trace_capacity=extra.pop('max_trace_events',0);require(self.trace_capacity==0,'dependency-only pager requires max_trace_events0');require(not extra,'unknown loader options')
   self.delegate=DefaultModelLoader(replace(load_config,load_format='safetensors',model_loader_extra_config={}))
  def download_model(self,model_config):checkpoint_guard(model_config.model)
  def load_weights(self,*_):raise RuntimeError('in-place TP2/EP2 reload unsupported')
  def load_model(self,vllm_config,model_config,prefix=''):
   import torch
   from vllm.distributed import get_tp_group,get_ep_group,get_pp_group,get_dp_group
   from vllm.model_executor.model_loader.utils import initialize_model,process_weights_after_loading
   from vllm.utils.torch_utils import set_default_torch_dtype
   from ..phase_journal import Journal,cpu_memory
   from ..hybrid_pager import HybridCudaMoEPager as CudaMoEPager
   from ..planner import TensorKey
   from ..hybrid_oracle import expected_hashes
   validate_config(vllm_config,model_config);contract=verify_source();identity=checkpoint_guard(model_config.model)
   tp,ep,pp=get_tp_group(),get_ep_group(),get_pp_group();rank=tp.rank_in_group;global_rank=torch.distributed.get_rank()
   local=validate_groups(global_rank,rank,ep.rank_in_group,pp.rank_in_group,tp.ranks,ep.ranks,pp.ranks,get_dp_group().world_size)
   require(os.environ.get('VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY')=='1','disable automatic pinning of whole CPU model')
   require(os.environ.get('NCCL_CUMEM_ENABLE')=='0'and os.environ.get('CUDA_MODULE_LOADING')=='EAGER','frozen job-scoped NCCL/module compatibility settings required')
   device=torch.device('cuda',torch.cuda.current_device())
   if self.mode=='resident':
    free,total=torch.cuda.mem_get_info(device);capacity=resident_capacity(free,total,vllm_config.cache_config.gpu_memory_utilization,vllm_config.cache_config.kv_cache_memory_bytes or 0)
    require(capacity['feasible'],'RESIDENT_CAPACITY_UNSUPPORTED '+json.dumps(capacity))
   from ..cuda_codec import packed_build_info
   library=Path(os.environ.get('FLUXMOE_CUDA_LIBRARY',''))
   if os.environ.get('FLUXMOE_ENABLE_PAPER_DYNAMIC')=='1':
    from ..paper_sources import bind_dynamic
    bind_dynamic() # NEW extended ABI, base K1 source/kernel unchanged; new target gate mandatory.
   else:require(library.is_file()and sha(library)==K1,'exact K1 prebuilt binary required; no implicit build')
   kernel=packed_build_info();require(kernel['global_fallback']is True and kernel['block_threads']==128,'K1 runtime kernel differs')
   from ..fast_codec import LIBRARY
   require(LIBRARY.is_file(),'prebuilt CPU codec required')
   folder=Path(os.environ['FLUXMOE_PHASE_JOURNAL_DIR']);folder.mkdir(parents=True,exist_ok=True)
   journal=Journal(folder/f'loader-global{global_rank}-pid{os.getpid()}.jsonl',global_rank=global_rank,pp_rank=pp.rank_in_group,tp_rank=rank,mode=self.mode,phase='initialize')
   import faulthandler
   diagnostic=(folder/f'diagnostic-stacks-global{global_rank}-pid{os.getpid()}.log').open('x')
   faulthandler.dump_traceback_later(90,repeat=True,file=diagnostic)
   def timed(name,action,**tags):
    begin=cpu_memory()
    try:
     with journal.span(name,**tags):return action()
    finally:
     try:
      free,total=torch.cuda.mem_get_info(device)
      journal.emit('stage_memory',stage=name,CPU_begin=begin,CPU_end=cpu_memory(),torch_allocated_bytes=torch.cuda.memory_allocated(device),
       torch_reserved_bytes=torch.cuda.memory_reserved(device),torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),driver_free_bytes=free,driver_total_bytes=total,
       scope='stage-boundary memory observations; host clocks separate from async GPU completion',**tags)
     except BaseException as exc:journal.emit('stage_memory_failed',stage=name,error=repr(exc))
   model=adapter=pager=None;torch.cuda.reset_peak_memory_stats(device)
   try:
    with set_default_torch_dtype(torch.bfloat16),torch.device('cpu'):
     model=timed('CPU_model_construct',lambda:initialize_model(vllm_config=vllm_config,model_config=model_config,prefix=prefix))
    timed('CPU_checkpoint_load',lambda:self.delegate.load_weights(model,model_config))
    runners,mapping=rank_runners(model,global_rank)
    require(all(r.routed_experts.w13_weight.device.type=='cpu'and r.routed_experts.w2_weight.device.type=='cpu'for r in runners),'expert GPU allocation before CPU staging')
    timed('per_module_GPU_postprocess',lambda:process_weights_after_loading(model,model_config,device));timed('postprocess_GPU_fence',lambda:torch.cuda.synchronize(device))
    reports=[inspect_ep2_runner(r,rank)for r in runners]
    weights=([r.routed_experts.w13_weight.detach()for r in runners],[r.routed_experts.w2_weight.detach()for r in runners])
    require(all(t.device.type=='cpu'and not t.is_pinned()for group in weights for t in group),'CPU backups must be borrowed unpinned storages')
    def digest(t):return hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    actual=timed('loaded_expert_hashes',lambda:[dict(layer=local['layers'][i],w13_sha256=digest(a),w2_sha256=digest(b))for i,(a,b)in enumerate(zip(*weights))])
    oracle=timed('independent_raw_TP_EP_oracle',lambda:expected_hashes(model_config.model,global_rank))
    require(actual==oracle['experts'],'expert ownership/layout differs from raw checkpoint')
    params=dict(model.named_parameters())
    # Identify experts by parameter identity, not by a guessed submodule prefix.
    expert_ids={id(getattr(r.routed_experts,n))for r in runners for n in('w13_weight','w2_weight')}
    dense={name:value for name,value in params.items()if id(value)not in expert_ids}
    require(set(dense)==set(oracle['dense']),'dense parameter names or omitted TP weights differ')
    actual_dense=timed('loaded_dense_TP_hashes',lambda:{name:digest(t)for name,t in dense.items()})
    require(actual_dense==oracle['dense'],'Q/K/V/O/vocab/norm/router TP slices differ from independent raw bytes')
    def move_dense():
     for value in dense.values():value.data=value.data.to(device)
     for module in model.modules():
      for name,value in module._buffers.items():
       if value is not None:module._buffers[name]=value.to(device)
    timed('nonexpert_parameters_buffers_H2D',move_dense)
    if self.mode=='paper':
     from ..paper_pager import MixedPager
     from ..paper_policy import Budget
     cache=read(os.environ['FLUXMOE_PAPER_FULL_CACHE']);bundle=read(os.environ['FLUXMOE_PAPER_PLANS'])
     require(bundle['source_id']==source_id()and bundle['exact_sources']is True and bundle['cache_manifest_sha256']==sha(os.environ['FLUXMOE_PAPER_FULL_CACHE']),'rank plan/cache mismatch')
     planned=bundle['ranks'][str(global_rank)];budget=Budget(**planned['budget_parameters'])
     free,total=torch.cuda.mem_get_info(device)
     require(budget.total<=int(total*vllm_config.cache_config.gpu_memory_utilization) and budget.kv==vllm_config.cache_config.kv_cache_memory_bytes,'rank budget exceeds actual GPU limit or KV differs')
     require(planned['plan']['budget']['total_GPU_bytes']-budget.dense<=free,'current free GPU memory cannot fit mixed allocation')
     pager=timed('mixed_native_pager_setup',lambda:MixedPager(*weights,global_rank,cache,planned['plan'],budget,journal))
     adapter=timed('mixed_EP2_VMM_bind',lambda:EP2PagedAdapter(runners,pager,rank,weights))
    elif self.mode=='paged':
     keys=[TensorKey(*key)for key in local['cpu_keys']]
     pager=timed('native_pager_setup',lambda:CudaMoEPager(*weights,cpu_fraction=local['cpu_fraction'],cpu_budget_bytes=local['cpu_budget_bytes'],
       cpu_keys=keys,device=device.index,preparation_backend='native',decoder='packed',max_trace_events=self.trace_capacity,
       phase_recorder=journal,global_layers=local['layers']))
     adapter=timed('EP2_VMM_bind',lambda:EP2PagedAdapter(runners,pager,rank,weights))
    else:
     def resident_upload():
      for r in runners:
       for name in('w13_weight','w2_weight'):
        t=getattr(r.routed_experts,name);t.data=t.data.to(device)
     timed('resident_expert_H2D',resident_upload)
    timed('initialization_completion',lambda:torch.cuda.synchronize(device))
    from ..v2_state_bootstrap import prewarm_v2_state_kernels
    bootstrap=timed('owned_V2_kernel_bootstrap',lambda:prewarm_v2_state_kernels(vllm_config,device))
    timed('both_rank_bootstrap_barrier',lambda:torch.distributed.barrier(group=tp.cpu_group))
    report=dict(topology=dict(tp=2,pp=2,dp=1,ep=2,world_size=4,global_rank=global_rank,tp_rank=rank,ep_rank=rank,pp_rank=pp.rank_in_group,expert_internal_tp=1),mapping=mapping,
      expert_weights=actual,dense_TP_hashes=actual_dense,independent_raw_oracle_verified=True,
      CPU_placement=(dict(policy='paper_dynamic',plan=planned)if self.mode=='paper'else local if self.mode=='paged'else dict(cpu_budget_bytes=0,cpu_keys=[],scope='true resident; no CPU expert backing after loading')),
      checkpoint=identity,packed_kernel=kernel,vllm_source_contract=contract,bootstrap=bootstrap,
      bootstrap_requires_resident_model=False,mode=self.mode,server_gpu_validated=False,formal_performance_allowed=False,
      cpu_restore_backup_bytes=sum(t.numel()*2 for g in weights for t in g)if adapter is not None else 0,
      torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    controller=Controller
    if self.mode=='paper':
     from ..paper_runtime import PaperController
     controller=PaperController
    model._fluxmoe_controller=controller(model,self.mode,report,adapter,pager)
    model._fluxmoe_controller.diagnostic_file=diagnostic
    return model.eval()
   except BaseException as original:
    faulthandler.cancel_dump_traceback_later();diagnostic.close()
    if adapter is not None:
     try:adapter.detach(restore_to_device=False)
     except BaseException as e:original.add_note('adapter cleanup failed: '+repr(e))
    if pager is not None:
     try:pager.close()
     except BaseException as e:original.add_note('pager cleanup failed: '+repr(e))
    raise
   finally:journal.close()
 class Paper(Loader):mode='paper'
 class Resident(Loader):mode='resident'
 for name,cls in [('fluxmoe_tp2pp2ep2_paper',Paper),('fluxmoe_tp2pp2ep2',Loader),('fluxmoe_tp2pp2ep2_resident',Resident)]:register_model_loader(name)(cls)
 _REGISTERED=True

class TP2PP2EP2WorkerExtension:
 def fluxmoe_paper_controlled_transition(self,action):
  import torch
  from types import MappingProxyType
  from ..planner import PlannerDecision
  from ..paper_policy import PaperPlanner,encode_state,restore_state
  c=self.model_runner.get_model()._fluxmoe_controller
  if c.mode=='resident':return dict(global_rank=torch.distributed.get_rank(),applicable=False)
  require(c.mode=='paper'and c.manager.suspend_actuation and not c.pager.residents,'explicit controlled all-P correctness test only')
  p=c.pager;require(not p._active and not p.prepared,'controlled transition needs quiescent boundary')
  before=encode_state(p.state);planner=PaperPlanner()
  require(action in('offload','restore'),'controlled offload/restore only')
  changes=planner._offload(p.state)if action=='offload'else dict(p.state._history[-1].before)if p.state._history else{}
  require(changes,'no reversible controlled change available')
  decision=PlannerDecision(action,tuple(changes),MappingProxyType(changes),None,'controlled lifecycle test; no empirical rho or performance claim',False,p.state.snapshot().version)
  with c.runtime_journal.span('controlled_'+action+'_prepare_publish_and_explicit_validation_fence'):
   p.prepare_changes(decision);p.management.synchronize();require(p.publish_prepared(),'controlled upload preparation incomplete');p.synchronize()
   c.manager.proposed=restore_state(p.specs,encode_state(p.state),p.budget.cpu_cap)
  return dict(global_rank=torch.distributed.get_rank(),applicable=True,action=action,before=before,after=encode_state(p.state),memory=p.memory(),scope='numeric lifecycle diagnostic outside forward/performance timing')
 def fluxmoe_paper_install(self):
  import torch
  from ..paper_runtime import Bridge,PaperController
  c=self.model_runner.get_model()._fluxmoe_controller
  if c.mode=='resident':return dict(global_rank=torch.distributed.get_rank(),resident=True,controller_active=False)
  require(isinstance(c,PaperController)and c.bridge is None,'paper controller missing/already installed')
  c.bridge=Bridge(self,c.manager)
  return dict(global_rank=torch.distributed.get_rank(),controller_active=True,CI=16,AG=.25,restore_threshold=.9)
 def fluxmoe_ep2_status(self,include_trace=False):
  from .engine import _kv_status
  import torch,resource
  from vllm.distributed import get_tp_group,get_pp_group
  rank=get_tp_group().rank_in_group;global_rank=torch.distributed.get_rank();pp_rank=get_pp_group().rank_in_group;c=self.model_runner.get_model()._fluxmoe_controller
  result=c.status(include_trace);free,total=torch.cuda.mem_get_info()
  try:pinned=torch.cuda.memory.host_memory_stats()
  except(AttributeError,RuntimeError)as exc:pinned=dict(unavailable=repr(exc))
  result.update(global_rank=global_rank,pp_rank=pp_rank,tp_rank=rank,pid=os.getpid(),kv_cache=_kv_status(self),runtime_memory=dict(pid=os.getpid(),GPU_uuid=str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),
   driver_free_bytes=free,driver_total_bytes=total,torch_allocated_bytes=torch.cuda.memory_allocated(),torch_reserved_bytes=torch.cuda.memory_reserved(),
   torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),cpu_max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,pinned_torch_allocator=pinned))
  return result
 def fluxmoe_ep2_trace_start(self,directory,mode):
  from ..hybrid_capture import SchedulerCapture
  import torch
  from vllm.distributed import get_pp_group
  require(getattr(self,'_ep2_capture',None)is None,'collector already installed')
  if mode=='figure6':require(getattr(self,'_ep2_kv',None)is None and getattr(self,'_ep2_activation',None)is None,'remove numeric KV/activation hooks before timing')
  self._ep2_capture=SchedulerCapture(self,directory,torch.distributed.get_rank(),mode)
  try:self._ep2_capture.install_worker_PP(self,get_pp_group())
  except BaseException:
   self._ep2_capture.finish(True);self._ep2_capture=None;raise
  return dict(mode=mode,global_rank=torch.distributed.get_rank())
 def fluxmoe_ep2_round_begin(self,round_id,requests):
  self._ep2_capture.begin_round(round_id,requests);return dict(registered=len(requests),round=round_id)
 def fluxmoe_ep2_round_end(self):
  import torch
  return dict(global_rank=torch.distributed.get_rank(),**self._ep2_capture.end_round())
 def fluxmoe_ep2_trace_finish(self,failed=False):
  capture=getattr(self,'_ep2_capture',None)
  if capture is None:return dict(active=False,hooks_restored=True)
  try:return capture.finish(failed)
  finally:self._ep2_capture=None
 def fluxmoe_ep2_fence(self):
  import torch
  handles=list(getattr(self,'_pp_send_work',[]))
  for handle in handles:handle.wait()
  self._pp_send_work=[]
  torch.cuda.synchronize();return dict(global_rank=torch.distributed.get_rank(),pid=os.getpid(),all_local_streams_completed=True,
   owned_PP_send_handles_completed=len(handles),PP_send_handles_remaining=len(self._pp_send_work))
 def fluxmoe_ep2_validate_sources(self):
  import torch
  c=self.model_runner.get_model()._fluxmoe_controller
  if c.pager is not None:c.pager.synchronize()
  return dict(global_rank=torch.distributed.get_rank(),sticky_decoder_errors_checked=c.pager is not None)
 def fluxmoe_ep2_kv_start(self):
  from ..hybrid_kv import install
  return install(self)
 def fluxmoe_ep2_kv_finish(self,directory):
  from ..hybrid_kv import finish
  return finish(self,directory)
 def fluxmoe_ep2_activation_start(self,directory,round_index):
  from ..hybrid_activation import HybridActivation
  require(getattr(self,'_ep2_activation',None)is None,'activation capture already active')
  self._ep2_activation=HybridActivation(self,directory,round_index);return dict(active=True)
 def fluxmoe_ep2_activation_finish(self,failed=False):
  capture=getattr(self,'_ep2_activation',None)
  if capture is None:return dict(active=False,hooks_removed=True)
  try:return capture.finish(failed)
  finally:self._ep2_activation=None
 def fluxmoe_ep2_close(self):
  import torch
  from ..hybrid_kv import abort as abort_kv
  c=self.model_runner.get_model()._fluxmoe_controller;errors=[];out={}
  for name,fn in [('activation',lambda:self.fluxmoe_ep2_activation_finish(True)),('collector',lambda:self.fluxmoe_ep2_trace_finish(True)),('KV_hooks',lambda:abort_kv(self))]:
   try:out[name]=fn()
   except BaseException as exc:errors.append(name+': '+repr(exc))
  arenas=list(c.pager._arenas.values())if c.pager is not None else[];sources=list(c.pager._sources.values())if c.pager is not None else[]
  tickets=[]
  if c.mode=='paper':
   sources+=list(c.pager.retired)+[v for b,v in c.pager.prepared.values()if b=='compressed'];tickets=list(c.pager.tickets)
  try:c.close();torch.cuda.synchronize()
  except BaseException as exc:errors.append('model_close: '+repr(exc))
  out.update(global_rank=torch.distributed.get_rank(),closed=c.closed,errors=errors,mode=c.mode,pager_closed=c.pager._closed if c.pager else None,
    arenas_checked=len(arenas),sources_checked=len(sources),all_arenas_closed=all(a.closed for a in arenas),all_sources_closed=all(s.closed for s in sources),
    remaining_tensor_leases=sum(a.live_tensor_leases for a in arenas),retirement_tickets_checked=len(tickets),all_retirement_tickets_closed=all(t.closed for t in tickets),expert_parameters_on_CPU=(all(getattr(r.routed_experts,n).device.type=='cpu'for r in c.adapter.runners for n in('w13_weight','w2_weight'))if c.adapter is not None else None))
  require(not errors,'EP2 cleanup failed: '+str(out));return out
 def fluxmoe_ep2_interrupt_probe(self):
  import torch
  c=self.model_runner.get_model()._fluxmoe_controller
  if c.adapter is None:return dict(global_rank=torch.distributed.get_rank(),applicable=False,mode=c.mode)
  class Interrupted(Exception):pass
  observed=False
  try:
   with c.adapter.iteration():
    if c.pager is not None:c.pager.acquire(0)
    else:c.adapter.acquire(0)
    raise Interrupted('owned terminal first-layer acquire interruption')
  except Interrupted:observed=True
  require(observed and c.adapter._failed and not c.adapter._active,'interruption failed to drain adapter state')
  return dict(global_rank=torch.distributed.get_rank(),applicable=True,exception_observed=True,adapter_failed=True,adapter_active=False,cleanup=self.fluxmoe_ep2_close())
 def fluxmoe_ep2_measurement_ready(self):
  import torch
  require(all(getattr(self,name,None)is None for name in('_ep2_capture','_ep2_kv','_ep2_activation')),'numeric/scheduler hooks cannot be active for unprofiled measurement')
  require(not torch.autograd._profiler_enabled(),'Torch profiler active')
  c=self.model_runner.get_model()._fluxmoe_controller;require(not c.closed,'model closed')
  if c.pager is not None:
   mem=c.pager.memory();require(mem['hot_path_timing_events_enabled']is False and mem['trace_recording_enabled']is False and not mem['materialization_diagnostic'],'pager diagnostic events active')
  model=c.model
  require(list(model._forward_pre_hooks.values())==[c.before]and list(model._forward_hooks.values())==[c.after],'unexpected root diagnostic hooks')
  return dict(global_rank=torch.distributed.get_rank(),numeric_and_scheduler_hooks_absent=True,profiler_active=False)

if os.environ.get('FLUXMOE_ENABLE_TP2_PP2_EP2')=='1':register_tp2pp2ep2_loaders()

