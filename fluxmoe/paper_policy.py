"""Paper §§4.1–4.3, Eq3–11; pure integer budgets and reversible decisions.

Layer choice order is an explicitly documented independent implementation
choice: keep cheapest marginal resident layers; reclaim largest marginal bytes,
ties descending global layer. Tensor order follows the paper exactly.
"""
import math
from dataclasses import dataclass
from .hybrid_contract import *
from .hybrid_capacity import rank_weights
from .planner import TensorKey,TensorSpec,ResidencyState,ResidencyPlanner,PlannerDecision

RAW={'gate_up':234881024,'down':117440512}
LAYER_RAW=4*sum(RAW.values())

def key_text(key):return f'{key.layer}:{key.expert}:{key.projection}'
def text_key(value):
 l,e,p=value.split(':');return TensorKey(int(l),int(e),p)
def native_bytes(container_bytes,count):
 """dfloat11 压缩源的显存字节（native/huffman_dynamic.cu 的分配）：符号尾数、码流加 8 字节填充、
 18 张查找表、每 64 bit 码流段 5 bit 的 gap（每 512 段一个 block，占 80 个字，另加 1 个填充字）、
 每 block 起点加末项、错误标志。FMBF 容器为 288 字节头部、符号尾数与码流。"""
 payload=container_bytes-288-count;blocks=((payload+7)//8+511)//512
 return count+payload+8+18*256+4*(80*blocks+1)+4*(blocks+1)+4

@dataclass(frozen=True)
class Budget:
 total:int
 dense:int
 kv:int
 runtime:int
 raw_layer:int=LAYER_RAW
 cpu_cap:int=16*LAYER_RAW//8
 def __post_init__(self):
  require(all(type(x)is int and x>=0 for x in(self.total,self.dense,self.kv,self.runtime,self.cpu_cap))and self.raw_layer>0,'invalid byte budget')
 def account(self,specs,backends,pending_gpu=0,pending_cpu=0):
  layers=sorted({k.layer for k in specs});res=[];compressed=cpu=0
  for l in layers:
   values={v for k,v in backends.items()if k.layer==l}
   require(not('resident'in values and values!={'resident'}),'whole-layer resident invariant')
   if values=={'resident'}:res.append(l)
  for k,v in backends.items():
   if v=='compressed':compressed+=specs[k].compressed_bytes
   elif v=='cpu':cpu+=specs[k].raw_bytes
   else:require(v=='resident','unknown backend')
  physical=(len(res)+2)*self.raw_layer
  gpu=self.dense+self.kv+self.runtime+physical+compressed+pending_gpu
  return dict(GPU_limit_bytes=self.total,dense_bytes=self.dense,KV_bytes=self.kv,runtime_reserve_bytes=self.runtime,
   resident_layers=res,dedicated_resident_bytes=len(res)*self.raw_layer,reusable_two_layer_bytes=2*self.raw_layer,
   compressed_source_bytes=compressed,pending_retired_or_upload_bytes=pending_gpu,total_GPU_bytes=gpu,
   GPU_margin_bytes=self.total-gpu,pinned_CPU_bytes=cpu,pending_CPU_bytes=pending_cpu,CPU_cap_bytes=self.cpu_cap,
   fits=gpu<=self.total and cpu+pending_cpu<=self.cpu_cap)

def specs_from_manifest(manifest,rank,exact=True):
 require(manifest['revision']==REVISION,'pinned revision required');wanted=rank_spec(rank)['layers'];out={}
 for row in manifest['tensors']:
  if row['global_rank']!=rank:continue
  k=TensorKey(row['global_layer'],row['local_expert'],row['projection'])
  require(k.layer in wanted and k.expert in range(4)and k not in out,'unknown/duplicate tensor')
  require(row['raw_bytes']==RAW[k.projection],'unsharded EP expert required')
  if exact:require(row['exact']is True,'complete exact512-source metadata required before target planning')
  out[k]=TensorSpec(k,row['raw_bytes'],native_bytes(row['container_bytes'],row['raw_bytes']//2))
 require(len(out)==128,'all128projection sources/rank required, including old CPU-backed tensors');return out

def initial_plan(specs,budget,bandwidth=None):
 from .planner import initial_bandwidth_placement
 keys=initial_bandwidth_placement(specs.values(),*bandwidth,cpu_budget_bytes=budget.cpu_cap)if bandwidth is not None else()
 state=ResidencyState(specs.values(),cpu_keys=keys,cpu_budget_bytes=budget.cpu_cap)
 # Budget-forced offload is separate from bandwidth placement. No fabricated
 # beta_cpu/beta_gpu values are substituted for unmeasured rates.
 planner=ResidencyPlanner();forced=[]
 while not budget.account(specs,state.backends)['fits']:
  changes=planner._offload(state)
  require(changes,'cannot fit minimal resident/KV/two-block plan within GPU/CPU budgets')
  state.stage(changes);state.publish_iteration();forced+=list(changes)
 layers=sorted({k.layer for k in specs});delta={l:budget.raw_layer-sum(s.compressed_bytes for k,s in specs.items()if k.layer==l and state.backends[k]=='compressed')for l in layers}
 for l in sorted(layers,key=lambda l:(delta[l],l)):
  trial=dict(state.backends);trial.update({k:'resident'for k in specs if k.layer==l})
  if budget.account(specs,trial)['fits']:state.stage({k:'resident'for k in specs if k.layer==l},between_launches=True);state.publish_iteration()
 account=budget.account(specs,state.backends);require(account['fits'],'invalid initial plan')
 rows=[]
 for l in layers:
  keys=[k for k in specs if k.layer==l];resident=l in state.resident_layers
  rows.append(dict(global_layer=l,resident=resident,raw_bytes=sum(specs[k].raw_bytes for k in keys),
   compressed_if_all_GPU_bytes=sum(specs[k].compressed_bytes for k in keys),marginal_residency_bytes=delta[l],
   CPU_keys=[key_text(k)for k in keys if state.backends[k]=='cpu'],
   reason='smallest marginal residency cost fitting rank GPU/KV budget'if resident else'additional dedicated layer would exceed rank GPU/KV budget'))
 return dict(resident_layers=sorted(state.resident_layers),backends={key_text(k):v for k,v in state.backends.items()},
  per_layer=rows,budget=account,budget_forced_CPU=[key_text(k)for k in forced],
  initial_bandwidth_placement=dict(beta_CPU=bandwidth[0],beta_GPU=bandwidth[1],CPU_continuous_share=bandwidth[0]/sum(bandwidth),Eq7_enabled=True)if bandwidth is not None else'not used without measured effective beta; runtime Algorithm2 does not require guessed bandwidth',
  layer_order='ascending marginal GPU bytes, global layer ascending tie; independent choice not specified by paper')

class PaperPlanner(ResidencyPlanner):
 def observe(self,state,**kwargs):
  d=super().observe(state,**kwargs)
  if d.action!='reclaim_layer':return d
  layer=max(state.resident_layers,key=lambda l:(sum(state.specs[k].raw_bytes-state.specs[k].compressed_bytes for k in state.specs if k.layer==l),l))
  changes={k:'compressed'for k in state.specs if k.layer==layer}
  return self._decision(state,'reclaim_layer','largest marginal GPU release; layer mapping deferred until relaunch',d.rho,changes,True)

def encode_state(state):
 return dict(backends={key_text(k):v for k,v in state.backends.items()},version=state.snapshot().version,
  history=[{key_text(k):v for k,v in step.before.items()}for step in state._history])

def restore_state(specs,record,cpu_cap):
 from .planner import _Reclamation
 from types import MappingProxyType
 b={text_key(k):v for k,v in record['backends'].items()};require(set(b)==set(specs),'state/source tensor set differs')
 resident={k.layer for k,v in b.items()if v=='resident'};cpu={k for k,v in b.items()if v=='cpu'}
 state=ResidencyState(specs.values(),resident,cpu,cpu_cap)
 from .planner import BackendSnapshot
 state.metadata._snapshot=BackendSnapshot(record.get('version',0),MappingProxyType(b))
 state._history=[_Reclamation(MappingProxyType({text_key(k):v for k,v in step.items()}))for step in record.get('history',[])]
 return state
