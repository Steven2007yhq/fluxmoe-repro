"""Both TP attention shards, all32layers; preserve existing BF16 history oracle."""
import copy
import hashlib
import math
from pathlib import Path
import re
from .hybrid_contract import require,rank_spec
from .bf16_attention_reference import REFERENCE

def install(worker):
 import torch
 from vllm.model_executor.layers.attention import Attention
 from .pp4_kv_checks import KVHistoryObserver
 require(getattr(worker,'_ep2_kv',None)is None,'KV observers already installed');rank=torch.distributed.get_rank();spec=rank_spec(rank);layers=[]
 try:
  for module in worker.model_runner.get_model().modules():
   if isinstance(module,Attention):
    match=re.search(r'\.layers\.(\d+)\.',module.layer_name);require(match is not None,'global attention layer identity absent')
    require(module.num_heads==16 and module.num_kv_heads==4 and module.head_size==128,'TP attention head shard differs')
    observer=KVHistoryObserver(module);observer.data.update(global_rank=rank,tp_rank=spec['tp_rank'],pp_rank=spec['pp_rank'],query_heads=16,kv_heads=4,head_dim=128)
    layers.append((int(match[1]),observer))
  require([i for i,_ in layers]==spec['layers'],'all32 ordered attention layers per TP rank required')
 except BaseException:
  for _,o in layers:o.remove()
  raise
 worker._ep2_kv=layers;return dict(global_rank=rank,layers=16,independent_original_KV_history=True)

def abort(worker):
 layers=getattr(worker,'_ep2_kv',None)
 if layers is not None:
  for _,o in layers:o.remove()
  worker._ep2_kv=None
 return dict(hooks_removed=True)

def finish(worker,directory):
 import numpy as np
 import torch
 import torch
 rank=torch.distributed.get_rank();spec=rank_spec(rank);require(getattr(worker,'_ep2_kv',None)is not None,'KV observations missing')
 layers=worker._ep2_kv;rows=[dict(global_layer=i,**copy.deepcopy(o.data))for i,o in layers];arrays={}
 for layer,observer in layers:
  for label,sample in observer.reference_samples.items():
   for name,value in sample.items():
    prefix=f'L{layer}_{label}_'
    arrays[prefix+name]=(value.view(torch.uint16).numpy()if value.dtype==torch.bfloat16 else value.numpy())if isinstance(value,torch.Tensor)else np.asarray(value)
 require(arrays,'original input reference samples missing');path=Path(directory)/f'kv-reference-global{rank}.npz'
 try:
  with path.open('xb')as f:np.savez_compressed(f,**arrays)
  return dict(global_rank=rank,layers=rows,reference=dict(global_rank=rank,filename=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),arrays=len(arrays)))
 finally:abort(worker)

def audit_kv(rows,before,after):
 errors=[];totals=dict(cache_write_checks=0,history_read_checks=0,history_value_checks=0)
 if sorted(r.get('global_rank')for r in rows)!=[0,1,2,3]:errors.append('both unique TP rank KV traces required')
 if sorted(w.get('global_rank')for w in before)!=[0,1,2,3]or sorted(w.get('global_rank')for w in after)!=[0,1,2,3]:errors.append('unique before/after workers required')
 starts={w['global_rank']:w for w in before};ends={w['global_rank']:w for w in after}
 for rank in range(4):
  subset=[r for r in rows if r['global_rank']==rank]
  if len(subset)!=1:continue
  layers=subset[0]['layers']
  if [x['global_layer']for x in layers]!=rank_spec(rank)['layers']:errors.append('missing/duplicate global layers on TP rank'+str(rank))
  for x in layers:
   label=f"TP{rank}/L{x['global_layer']}"
   if (x.get('query_heads'),x.get('kv_heads'),x.get('head_dim'))!=(16,4,128):errors.append(label+': wrong attention shard')
   if x.get('history_oracle')!='retained original BF16 K/V inputs, not the cache being tested'or x.get('attention_reference')!=REFERENCE:errors.append(label+': independent reference missing')
   if (x.get('attention_atol'),x.get('attention_rtol'))!=(1e-3,1e-2):errors.append(label+': changed attention tolerance')
   for key in('prefill_forwards','decode_forwards','chunked_prefill_forwards','rewritten_slots','cache_write_checks','history_read_checks','history_value_checks'):
    if type(x.get(key))is not int or x[key]<=0:errors.append(label+': missing actual '+key)
    elif key in totals:totals[key]+=x[key]
   for key in('cache_write_failures','history_read_failures','history_missing_slots','history_value_failures','nonfinite_attention_checks'):
    if type(x.get(key))is not int or x[key]!=0:errors.append(label+': failed '+key)
   value=x.get('max_attention_abs_error')
   if not isinstance(value,(int,float))or not math.isfinite(value)or value<0:errors.append(label+': nonfinite/absent error')
   if not x.get('steps'):errors.append(label+': raw KV steps missing')
  a=starts.get(rank,{}).get('kv_cache',{});b=ends.get(rank,{}).get('kv_cache',{})
  for key in('tensors','tensor_bytes','num_blocks'):
   if not a.get(key)or a.get(key)!=b.get(key):errors.append('TP'+str(rank)+': KV allocation missing/changed '+key)
 return dict(status='failed'if errors else'passed',errors=errors,counts=totals,global_layers=32,TP_attention_shards=64,formal_performance_allowed=False)

