"""Exact target plans or explicitly conservative local previews; no GPU access."""
import argparse
from dataclasses import asdict
from pathlib import Path
from .hybrid_contract import *
from .hybrid_capacity import rank_weights
from .paper_policy import *
from .paper_cache import preview

def build(cache,total=46068*2**20,kv=17*2**20,reserve=2*2**30,exact=True,controlled_residents=None,prior=None,bandwidth_profile=None):
 require(total>0 and kv>0 and reserve>=0,'invalid byte limits')
 require(cache['status']=='CPU_full512_prepared'if exact else cache['status']=='CPU_PREVIEW_UPPER_BOUNDS_NOT_TARGET_CACHE','exact/preview manifest status mismatch')
 if controlled_residents is not None:require(controlled_residents in(0,8,16),'controlled correctness cases only U0/U8/U16')
 from .paper_bandwidth import measured_rates
 rates=measured_rates(bandwidth_profile)if bandwidth_profile is not None else None
 ranks={}
 for rank in range(4):
  specs=specs_from_manifest(cache,rank,exact);budget=Budget(int(total*.90),rank_weights(rank)['dense_BF16_bytes'],kv,reserve)
  if prior is not None:
   record=prior['ranks'][str(rank)]['state'];state=restore_state(specs,record,budget.cpu_cap)
   require(budget.account(specs,state.backends)['fits'],'proposed next launch exceeds fixed budget; reduce KV or reject')
   plan=dict(**encode_state(state),resident_layers=sorted(state.resident_layers),budget=budget.account(specs,state.backends),per_layer=[dict(global_layer=l,resident=l in state.resident_layers,reason='preceding completed profile decisions; original LIFO history preserved')for l in state.layers])
  elif controlled_residents is None:plan=initial_plan(specs,budget,rates[rank]if rates is not None else None)
  else:
   # Alternating nonadjacent layers exercise resident holes and parity reuse.
   layers=rank_spec(rank)['layers'];chosen=layers if controlled_residents==16 else layers[::2]if controlled_residents==8 else[]
   state=ResidencyState(specs.values(),chosen,cpu_budget_bytes=budget.cpu_cap)
   account=budget.account(specs,state.backends);require(account['fits'],'controlled case does not fit budget')
   plan=dict(**encode_state(state),resident_layers=chosen,budget=account,per_layer=[dict(global_layer=l,resident=l in chosen,reason='CONTROLLED correctness coverage; not budget-selected performance result')for l in layers])
  ranks[str(rank)]=dict(rank_spec=rank_spec(rank),budget_parameters=asdict(budget),plan=plan)
 return dict(protocol='paper-mixed-v1',revision=REVISION,source_id=source_id(),exact_sources=exact,ranks=ranks,
  controlled_correctness_only=controlled_residents is not None,formal_performance_allowed=False,
  scope='actual plan requires exact512 cache and runtime free-memory/alignment checks; historical A40 total is a planning assumption',
  initial_bandwidth_rule='Eq7 enabled only with separately measured effective beta; absent here, initial layer allocation uses exact bytes and explicit budget')

def main():
 p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--exact-cache',type=Path);g.add_argument('--preview-existing448',type=Path)
 p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu-total-bytes',type=int,default=46068*2**20);p.add_argument('--kv-bytes',type=int,default=17*2**20);p.add_argument('--runtime-reserve-bytes',type=int,default=2*2**30);p.add_argument('--controlled-residents',type=int,choices=(0,8,16));p.add_argument('--bandwidth-profile',type=Path);p.add_argument('--preceding-proposal',type=Path);a=p.parse_args()
 file=a.exact_cache or a.preview_existing448;cache=read(file);cache=cache if a.exact_cache else preview(cache)
 out=build(cache,a.gpu_total_bytes,a.kv_bytes,a.runtime_reserve_bytes,a.exact_cache is not None,a.controlled_residents,read(a.preceding_proposal)if a.preceding_proposal else None,read(a.bandwidth_profile)if a.bandwidth_profile else None)
 out['cache_manifest_sha256']=sha(file);out['bandwidth_profile_sha256']=sha(a.bandwidth_profile)if a.bandwidth_profile else None;save(a.output,out);print('EXACT_PLAN_READY'if a.exact_cache else'PREVIEW_ONLY_NOT_TARGET_READY')
if __name__=='__main__':main()
