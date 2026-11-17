"""Bounded semantic layer snapshots for correctness diagnosis ONLY.

Installed explicitly through PP4WorkerExtension, never used by formal timing.
Supports only the pinned Mixtral/no-prefix/no-preemption three-request trace.
Does not claim Qwen linear-state or GLM cache support.
"""
import hashlib
import inspect
import json
from pathlib import Path
import re

TARGETS=tuple((0,p)for p in range(16,23))+tuple((1,p)for p in range(29))+tuple((2,p)for p in range(234,297))
LENGTHS=(16,22,290)

class SemanticProgress:
 def __init__(self,lengths=LENGTHS):
  if len(set(lengths))!=len(lengths):raise ValueError('ambiguous prompt lengths require actual scheduler request-ID adapter')
  self.lengths=lengths;self.owners={};self.progress={}
 def label(self,queries,lengths,blocks):
  if not(len(queries)==len(lengths)==len(blocks)):raise ValueError('incomplete scheduler geometry')
  result=[]
  for q,end,table in zip(queries,lengths,blocks):
   if q<=0 or end<q or not table:raise ValueError('invalid actual query metadata')
   first=table[0];start=end-q
   if start==0:
    candidates=[i for i,n in enumerate(self.lengths)if i not in self.progress and n>=end]
    exact=[i for i in candidates if self.lengths[i]==end]
    candidates=exact or candidates
    if len(candidates)!=1 or first in self.owners:raise ValueError('ambiguous request ownership; do not infer from call order')
    req=candidates[0];self.owners[first]=req;self.progress[req]=0
   else:
    if first not in self.owners:raise ValueError('unknown original block owner')
    req=self.owners[first]
   if self.progress[req]!=start:raise ValueError('noncontiguous history/preemption/reuse inside a batch')
   self.progress[req]=end;result.extend((req,p)for p in range(start,end))
  return result

class ActivationTrace:
 def __init__(self,worker,directory,round_index,targets=TARGETS,max_bytes=256*2**20):
  from vllm.distributed import get_pp_group
  from vllm.model_executor.layers.attention import Attention
  if round_index not in(0,1):raise ValueError('round must be0/1')
  self.rank=get_pp_group().rank_in_group;self.round=round_index
  self.path=Path(directory)/f'pp{self.rank}';self.path.mkdir(parents=True,exist_ok=False)
  self.limit=max_bytes;self.bytes=0;self.rows=[];self.schedule=[];self.handles=[];self.current={};self.progress={};self.targets=set(map(tuple,targets));self.closed=False
  model=worker.model_runner.get_model();inner=model.model
  if (inner.start_layer,inner.end_layer)!=(self.rank*8,(self.rank+1)*8):raise ValueError('only verified pinned Mixtral PP4 partition supported')
  try:
   for layer in range(inner.start_layer,inner.end_layer):
    decoder=inner.layers[layer];attn=[m for m in decoder.modules()if isinstance(m,Attention)]
    if len(attn)!=1:raise ValueError('one ordinary Attention per Mixtral decoder required')
    attention=attn[0];self.progress[layer]=SemanticProgress()
    def before(module,args,kwargs,layer=layer,attention=attention):
     from vllm.forward_context import get_forward_context
     metadata=get_forward_context().attn_metadata
     if not isinstance(metadata,dict)or attention.layer_name not in metadata:raise ValueError('real causal per-layer attention metadata required')
     m=metadata[attention.layer_name]
     if not m.causal:raise ValueError('noncausal trace unsupported')
     starts=m.query_start_loc.cpu().tolist();ends=m.seq_lens.cpu().tolist();blocks=m.block_table.cpu().tolist()
     q=[b-a for a,b in zip(starts,starts[1:])]
     labels=self.progress[layer].label(q,ends,blocks)
     if starts[0]!=0 or starts[-1]!=len(labels)or len(labels)!=m.num_actual_tokens:raise ValueError('actual token geometry mismatch')
     self.current[layer]=[(i,key)for i,key in enumerate(labels)if key in self.targets]
     self.schedule.append(dict(layer=layer,query_lens=q,seq_lens=ends,first_blocks=[b[0]for b in blocks],labels=labels))
     bound=inspect.signature(module.forward).bind_partial(*args,**kwargs)
     self.capture(layer,'layer_input',bound.arguments)
    self.handles.append(decoder.register_forward_pre_hook(before,with_kwargs=True))
    def hook(stage,layer):
     def after(module,args,kwargs,output):self.capture(layer,stage,output)
     return after
    for name,stage in [('input_layernorm','input_norm'),('self_attn','attention_output'),('post_attention_layernorm','post_attention_norm'),('block_sparse_moe','moe_output')]:
     module=getattr(decoder,name,None)
     if module is None:raise ValueError('pinned Mixtral diagnostic module missing: '+name)
     self.handles.append(module.register_forward_hook(hook(stage,layer),with_kwargs=True))
    gate=getattr(decoder.block_sparse_moe,'gate',None)
    if gate is not None:self.handles.append(gate.register_forward_hook(hook('router_output',layer),with_kwargs=True))
    self.handles.append(decoder.register_forward_hook(hook('layer_output',layer),with_kwargs=True))
  except BaseException:
   self.remove();raise
 def capture(self,layer,stage,value):
  import torch
  import numpy as np
  selected=self.current.get(layer,[])
  if not selected:return
  def visit(v,name):
   if isinstance(v,torch.Tensor):
    if not v.dtype.is_floating_point:return
    if v.ndim<2 or v.shape[0]<=max(i for i,_ in selected):raise ValueError('floating activation does not have scheduled-token leading dimension')
    ids=torch.tensor([i for i,_ in selected],device=v.device)
    raw=v.detach().index_select(0,ids).contiguous().cpu()
    array=raw.float().numpy()
    if not np.isfinite(array).all():raise ValueError('nonfinite layer activation')
    if self.bytes+array.nbytes+512>self.limit:raise RuntimeError('activation trace cap exceeded; fail and preserve, never silently truncate')
    filename=f'activation-{len(self.rows):06d}.npy';path=self.path/filename
    with path.open('xb')as f:np.save(f,array,allow_pickle=False)
    self.bytes+=path.stat().st_size
    self.rows.append(dict(round=self.round,pp_rank=self.rank,global_layer=layer,stage=stage,tensor=name,
      labels=[dict(request=r,input_position=p)for _,(r,p)in selected],filename=filename,
      shape=list(array.shape),original_dtype=str(raw.dtype),
      original_storage_sha256=hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest(),
      sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
   elif isinstance(v,dict):
    for k,item in sorted(v.items()):visit(item,name+'.'+str(k))
   elif isinstance(v,(tuple,list)):
    for i,item in enumerate(v):visit(item,name+'.'+str(i))
  visit(value,'activation')
 def remove(self):
  for h in self.handles:h.remove()
  self.handles=[]
 def finish(self,failed=False):
  if self.closed:raise RuntimeError('trace already finalized')
  self.remove();self.closed=True
  result=dict(status='failed'if failed else'completed',round=self.round,pp_rank=self.rank,bytes=self.bytes,
    targets=[list(x)for x in sorted(self.targets)],max_bytes=self.limit,rows=self.rows,schedule=self.schedule,
    scope='selected semantic positions, all rank-local layers; synchronous diagnostics, never performance',
    formal_performance_allowed=False)
  path=self.path/'manifest.json'
  with path.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
  return dict(pp_rank=self.rank,status=result['status'],rows=len(self.rows),bytes=self.bytes,
    manifest=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),hooks_removed=True)

