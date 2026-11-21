"""CPU-staged PP1 loader using existing cache512 containers; never encode/build/download."""
from dataclasses import replace
import hashlib,json,os,time
from pathlib import Path
from fluxmoe.tp2pp1.pp1_contract import *
from fluxmoe.integrations.tp2ep2 import EP2PagedAdapter,checkpoint_guard,rank_runners,verify_source,inspect_ep2_runner
from fluxmoe.tp2pp1.pp1_long_config import point_host_memory_node,point_releases_cpu_backups,qualified_long_cache
from fluxmoe.tp2pp1.host_numa import bind
from fluxmoe.tp2pp1.pp1_long_runtime_config import validate_long_method_config
_REGISTERED=False

def register_pp1_long_cached_loader():
 global _REGISTERED
 if _REGISTERED:return
 from vllm.model_executor.model_loader import register_model_loader
 from vllm.model_executor.model_loader.base_loader import BaseModelLoader
 from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
 class Loader(BaseModelLoader):
  mode='paper'
  def __init__(self,load_config):
   super().__init__(load_config);extra=dict(load_config.model_loader_extra_config or {})
   require(extra.pop('experimental_tp2pp1_cache',False)is True and extra.pop('confirm_CTA128',False)is True,'explicit candidate/CTA128 options required')
   self.trace_capacity=extra.pop('max_trace_events',0);require(not extra,'unknown loader options')
   self.delegate=DefaultModelLoader(replace(load_config,load_format='safetensors',model_loader_extra_config={}))
  def download_model(self,model_config):checkpoint_guard(model_config.model)
  def load_weights(self,*_):raise RuntimeError('in-place TP2/EP2 reload unsupported')
  def load_model(self,vllm_config,model_config,prefix=''):
   require(self.mode=='paper','only cache-backed static PP1 is enabled')
   arm,cache,bundle=qualified_long_cache()
   import torch
   from vllm.distributed import get_tp_group,get_ep_group,get_pp_group,get_dp_group
   from vllm.model_executor.model_loader.utils import initialize_model,process_weights_after_loading
   from vllm.utils.torch_utils import set_default_torch_dtype
   from fluxmoe.phase_journal import Journal,cpu_memory
   from fluxmoe.ep2_oracle import expected_hashes
   validate_long_method_config(vllm_config,model_config);contract=verify_source();identity=checkpoint_guard(model_config.model)
   tp,ep=get_tp_group(),get_ep_group();rank=tp.rank_in_group
   bind(point_host_memory_node(rank))  # 专家 pinned 源与 host-KV 池都在此后分配
   local=validate_groups(rank,ep.rank_in_group,tp.ranks,ep.ranks,get_pp_group().world_size,get_dp_group().world_size)
   require(os.environ.get('VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY')=='1','disable automatic pinning of whole CPU model')
   require(os.environ.get('NCCL_CUMEM_ENABLE')=='0'and os.environ.get('CUDA_MODULE_LOADING')=='EAGER','frozen job-scoped NCCL/module compatibility settings required')
   device=torch.device('cuda',torch.cuda.current_device())
   from fluxmoe.cuda_codec import packed_build_info
   validate_start_environment()
   from fluxmoe.paper_sources import bind_dynamic
   bind_dynamic()  # Reuse the verified dynamic ABI and unmodified CTA128 native binary.
   kernel=packed_build_info();require(kernel['global_fallback']is True and kernel['block_threads']==128,'K1 runtime kernel differs')
   from fluxmoe.fast_codec import LIBRARY
   require(LIBRARY.is_file(),'prebuilt CPU codec required')
   folder=Path(os.environ['FLUXMOE_PHASE_JOURNAL_DIR']);folder.mkdir(parents=True,exist_ok=True)
   journal=Journal(folder/f'loader-global{rank}-pid{os.getpid()}.jsonl',global_rank=rank,tp_rank=rank,pp_rank=0,mode=self.mode,phase='initialize')
   import faulthandler
   diagnostic=(folder/f'diagnostic-stacks-tp{rank}-pid{os.getpid()}.log').open('x')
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
    runners,mapping=rank_runners(model,rank)
    require(all(r.routed_experts.w13_weight.device.type=='cpu'and r.routed_experts.w2_weight.device.type=='cpu'for r in runners),'expert GPU allocation before CPU staging')
    timed('per_module_GPU_postprocess',lambda:process_weights_after_loading(model,model_config,device));timed('postprocess_GPU_fence',lambda:torch.cuda.synchronize(device))
    reports=[inspect_ep2_runner(r,rank)for r in runners]
    weights=([r.routed_experts.w13_weight.detach()for r in runners],[r.routed_experts.w2_weight.detach()for r in runners])
    require(all(t.device.type=='cpu'and not t.is_pinned()for group in weights for t in group),'CPU backups must be borrowed unpinned storages')
    # 对副本取 numpy 视图：numpy 视图会把原张量的存储标记为不可缩小，之后无法释放 CPU 上的专家原始权重
    def digest(t):return hashlib.sha256(t.detach().clone(memory_format=torch.contiguous_format).view(torch.uint8).numpy()).hexdigest()
    actual=timed('loaded_expert_hashes',lambda:[dict(layer=i,w13_sha256=digest(a),w2_sha256=digest(b))for i,(a,b)in enumerate(zip(*weights))])
    oracle=timed('independent_raw_TP_EP_oracle',lambda:expected_hashes(model_config.model,rank))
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
    def rebuild_rope_cache():
     # vLLM 原生加载在目标 GPU 上构建模型，RoPE cos/sin 缓存随之在 GPU 上计算；这里同样在 GPU 上重算，替换 CPU 构建时算出的缓存
     from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbeddingBase
     ropes={id(m):m for m in model.modules()if isinstance(m,RotaryEmbeddingBase)}
     require(len(ropes)>0 and all(not m.use_flashinfer and not m.use_aiter and m.cos_sin_cache.dtype==m.dtype for m in ropes.values()),'unexpected RoPE module state')
     for m in ropes.values():
      with torch.device(device):m.cos_sin_cache=m._compute_cos_sin_cache().to(m.dtype)
    timed('rope_cache_GPU_rebuild',rebuild_rope_cache)
    from fluxmoe.tp2pp1.pp1_pager import MixedPager
    from fluxmoe.tp2pp1.pp1_policy import Budget
    planned=bundle['ranks'][str(rank)];budget=Budget(**planned['budget_parameters'])
    free,total=torch.cuda.mem_get_info(device)
    require(budget.total<=int(total*vllm_config.cache_config.gpu_memory_utilization)and budget.kv==vllm_config.cache_config.kv_cache_memory_bytes,'actual GPU limit/KV differs')
    require(planned['plan']['budget']['total_GPU_bytes']-budget.dense<=free,'current free GPU cannot fit cached PP1 allocation')
    pager=timed('cached_PP1_native_pager_setup',lambda:MixedPager(*weights,rank,cache,planned['plan'],budget,journal))
    adapter=timed('PP1_cached_EP2_VMM_bind',lambda:EP2PagedAdapter(runners,pager,rank,weights))
    released=point_releases_cpu_backups()
    if released:
     # 静态放置的运行中不读 CPU 上的专家原始权重（只在动态改放置与拆卸恢复时用）；在引擎分配 host-KV 之前把存储缩为 0，只留形状
     timed('CPU_expert_backups_release',lambda:[t.untyped_storage().resize_(0)for g in weights for t in g])
    timed('initialization_completion',lambda:torch.cuda.synchronize(device))
    from fluxmoe.v2_state_bootstrap import prewarm_v2_state_kernels
    bootstrap=timed('owned_V2_kernel_bootstrap',lambda:prewarm_v2_state_kernels(vllm_config,device))
    timed('both_rank_bootstrap_barrier',lambda:torch.distributed.barrier(group=tp.cpu_group))
    report=dict(topology=dict(tp=2,pp=1,dp=1,ep=2,world_size=2,global_rank=rank,tp_rank=rank,ep_rank=rank,pp_rank=0,expert_internal_tp=1),mapping=mapping,
      expert_weights=actual,dense_TP_hashes=actual_dense,independent_raw_oracle_verified=True,
      CPU_placement=dict(policy=f'PP1_static_{arm}',plan=planned),cache_rank_view=cache['rank_view'],checkpoint=identity,packed_kernel=kernel,vllm_source_contract=contract,bootstrap=bootstrap,
      bootstrap_requires_resident_model=False,mode=self.mode,server_gpu_validated=False,formal_performance_allowed=False,
      cpu_restore_backup_bytes=sum(t.numel()*2 for g in weights for t in g)if adapter is not None else 0,cpu_restore_backups_released=released,
      torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    from fluxmoe.tp2pp1.pp1_runtime import PaperController
    model._fluxmoe_controller=PaperController(model,self.mode,report,adapter,pager)
    model._fluxmoe_controller.diagnostic_file=diagnostic
    # Periodic stack dumps are only needed during model initialization.
    faulthandler.cancel_dump_traceback_later()
    journal.emit('initialization_stack_timer_cancelled',fatal_dump_enabled=faulthandler.is_enabled())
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
 register_model_loader('fluxmoe_tp2ep2_paper_cached_long')(Loader)
 _REGISTERED=True
