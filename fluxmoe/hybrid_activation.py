"""All32layers for both TP ranks, using exact registered InputBatch identities."""
import hashlib
import inspect
import json
from pathlib import Path
from .activation_trace import ActivationTrace,TARGETS
from .hybrid_contract import require,rank_spec

class HybridActivation(ActivationTrace):
 def __init__(self,worker,directory,round_index,max_bytes=768*2**20):
  capture=getattr(worker,'_ep2_capture',None)
  require(capture is not None and capture.mode=='correctness','install exact-ID correctness collector first')
  self.capture_context=capture;self.rank=capture.rank;self.spec=rank_spec(self.rank);self.round=round_index;self.path=Path(directory)/f'rank{self.rank}';self.path.mkdir(parents=True,exist_ok=False)
  self.limit=max_bytes;self.bytes=0;self.rows=[];self.schedule=[];self.handles=[];self.current={};self.targets=set(TARGETS);self.closed=False
  model=worker.model_runner.get_model();require((model.model.start_layer,model.model.end_layer)==(self.spec['layers'][0],self.spec['layers'][-1]+1),'owned16layer stage required')
  try:
   for layer in self.spec['layers']:
    decoder=model.model.layers[layer]
    def before(module,args,kwargs,layer=layer):
     step=self.capture_context.current;require(step is not None and 'batch'in step,'activation missing actual InputBatch context')
     labels=[(r['ordinal'],p)for r in step['batch']['requests']for p in range(r['input_start'],r['input_end'])]
     self.current[layer]=[(i,key)for i,key in enumerate(labels)if key in self.targets]
     self.schedule.append(dict(layer=layer,round=step['round'],step=step['step'],semantic_key=step['batch']['semantic_key']))
     self.capture(layer,'layer_input',inspect.signature(module.forward).bind_partial(*args,**kwargs).arguments)
    self.handles.append(decoder.register_forward_pre_hook(before,with_kwargs=True))
    def hook(stage,layer):
     def after(module,args,kwargs,output):self.capture(layer,stage,output)
     return after
    for name,stage in [('input_layernorm','input_norm'),('self_attn','attention_output'),('post_attention_layernorm','post_attention_norm'),('block_sparse_moe','moe_output')]:
     module=getattr(decoder,name,None);require(module is not None,'missing pinned decoder module '+name)
     self.handles.append(module.register_forward_hook(hook(stage,layer),with_kwargs=True))
    gate=getattr(decoder.block_sparse_moe,'gate',None)
    if gate is not None:self.handles.append(gate.register_forward_hook(hook('router_output',layer),with_kwargs=True))
    self.handles.append(decoder.register_forward_hook(hook('layer_output',layer),with_kwargs=True))
  except BaseException:self.remove();raise
 def capture(self,layer,stage,value):
  count=len(self.rows);super().capture(layer,stage,value)
  for row in self.rows[count:]:row['global_rank']=row.pop('pp_rank');row['tp_rank']=self.spec['tp_rank'];row['pp_rank']=self.spec['pp_rank']
 def finish(self,failed=False):
  require(not self.closed,'activation trace already closed');self.remove();self.closed=True
  path=self.path/'manifest.json'
  result=dict(status='failed'if failed else'completed',round=self.round,global_rank=self.rank,tp_rank=self.spec['tp_rank'],pp_rank=self.spec['pp_rank'],bytes=self.bytes,targets=sorted(self.targets),rows=self.rows,schedule=self.schedule,
   scope='known99positions/all32layers/bothTP ranks; exact actual InputBatch IDs, not prompt-length inference',formal_performance_allowed=False)
  with path.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
  return dict(global_rank=self.rank,manifest=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),hooks_removed=True,status=result['status'])

