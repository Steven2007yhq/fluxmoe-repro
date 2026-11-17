"""CPU-only four-rank accounting. Actual CUDA peaks still require target evidence."""
from .hybrid_contract import *

def rank_weights(global_rank):
 spec=rank_spec(global_rank)
 expert=16*4*3*14336*4096*2
 attention=16*((2048+512+512)*4096*2+4096*2048*2)
 norm_router=16*(8*4096*2+2*4096*2)
 # Mixtral0.29 constructs BOTH vocab shards and final norm on EVERY PP rank.
 vocab_and_norm=2*16000*4096*2+4096*2
 return dict(**spec,expert_BF16_bytes=expert,attention_BF16_bytes=attention,
   layer_norm_router_BF16_bytes=norm_router,vocab_final_norm_BF16_bytes=vocab_and_norm,
   dense_BF16_bytes=attention+norm_router+vocab_and_norm,
   resident_weight_bytes=expert+attention+norm_router+vocab_and_norm,dense_parameters=83)

def report(cache,total_bytes=46068*2**20,util=.90,kv_bytes=17*2**20,context=512,reserve=2*2**30):
 require(cache['status']=='completed'and cache['revision']==REVISION and cache['chunk_size']==256,'frozen real64case cache required')
 cases={(c['layer'],c['logical_rank']):c for c in cache['cases']}
 require(len(cases)==len(cache['cases'])==64 and set(cases)=={(l,r)for l in range(32)for r in(0,1)},'complete unique64case coverage required')
 kv=kv_geometry(context,kv_bytes);rows=[]
 for rank in range(4):
  p=placement(rank);w=rank_weights(rank);container=raw=sources=upper=0
  for layer in p['layers']:
   tensors=cases[layer,p['tp_rank']]['tensors'];expected={(e,t)for e in p['experts']for t in('gate_up','down')if not(e==p['experts'][0]and t==('gate_up'if p['tp_rank']==0 else'down'))}
   require({(t['expert'],t['projection'])for t in tensors}==expected and len(tensors)==7,'cache/placement mapping differs')
   for t in tensors:
    count=t['raw_bytes']//2;chunks=(count+255)//256
    require(t['raw_bytes']==(2 if t['projection']=='gate_up'else 1)*14336*4096*2,'full expert shape required')
    container+=t['container_bytes'];raw+=t['raw_bytes'];sources+=1
    # FMBF header288 removed; native offset array, up-to512node tree,
    #10-bit uint32/uint64 tables, padded stream and error flag included.
    upper+=t['container_bytes']-288+8+(chunks+1)*8+512*12+1024*12+4
  require(raw==p['total_expert_bytes']-p['cpu_budget_bytes'],'expert volume mismatch')
  vmm=2*(4*2*14336*4096*2+4*4096*14336*2)
  resident=w['resident_weight_bytes']+kv_bytes+reserve
  paged=w['dense_BF16_bytes']+upper+vmm+kv_bytes+reserve
  budget=int(total_bytes*util)
  rows.append(dict(**w,cpu_offload_pinned_bytes=p['cpu_budget_bytes'],CPU_backup_expert_bytes=w['expert_BF16_bytes'],
   compressed_container_bytes=container,compressed_native_payload_upper_bytes=upper,compressed_sources=sources,
   VMM_two_slots_per_projection_bytes=vmm,KV_budget_bytes=kv_bytes,workspace_and_communication_reserve_bytes=reserve,
   resident_accounted_bytes=resident,paged_accounted_upper_bytes=paged,declared_budget_bytes=budget,
   resident_margin_bytes=budget-resident,paged_margin_bytes=budget-paged,
   feasible_by_accounting=resident<=budget and paged<=budget))
 return dict(status='CPU_accounting_only',topology=dict(TP=2,PP=2,EP=2,DP=1,world_size=4),ranks=rows,KV_geometry=kv,
  GPU_total_bytes_assumed=total_bytes,GPU_utilization=util,all_fit_by_accounting=all(r['feasible_by_accounting']for r in rows),
  caveats=['46068MiB is a historical device snapshot, not current free space','reserve2GiB is a planning allowance, not a measured peak',
   'native bound counts requested payload allocations; allocator/driver/context/NCCL costs use reserve','VMM byte count assumes granularity<=2MiB; these shard sizes align to2MiB',
   'actual free RAM/GPU, KV tensors, native allocations and initialization peaks must pass before timing'],
  formal_performance_allowed=False,GPU_runs=0)

def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 r=report(read(a.cache));r['cache_manifest_sha256']=sha(a.cache);save(a.output,r)
 print('FOUR_RANK_CAPACITY_ACCOUNTED',r['all_fit_by_accounting'])
if __name__=='__main__':main()
