"""Strict CPU re-audit of target policy/profile semantics. No proof from flags."""
import math
from .hybrid_contract import *
from .paper_policy import *

def audit_policy(run):
 require(run['mode']=='paper','paper mode required');shared={};summary=[]
 for w in run['final_workers']:
  rank=w['global_rank'];p=w['paper_policy'];m=w['pager_memory'];spec=rank_spec(rank)
  fixed=p['layer_mapping_fixed_this_launch'];require(fixed==m['resident_global_layers'],'within-launch resident set changed')
  require(p['KV_growth_within_launch_bytes']==0,'in-run KV resize must not be claimed')
  require(m['budget']['fits']and m['host_expert_budget_bytes']==16*LAYER_RAW//8,'GPU/CPU cap violated')
  require(set(p['state']['backends'])=={key_text(TensorKey(l,e,pr))for l in spec['layers']for e in range(4)for pr in RAW},'next-state tensor coverage differs')
  require(p['profiles'],'real scheduler-aligned completed profile coverage missing')
  for row in p['profiles']:
   loads={int(k):v for k,v in row['load_layer_ms'].items()};service={int(k):v for k,v in row['backend_service_ms_excluding_WAR'].items()}
   require(row['profiles_complete']and set(loads)==set(service)==set(spec['layers']),'all16rank layers/completed timestamps required')
   require(math.isfinite(row['forward_ms'])and row['forward_ms']>0 and all(math.isfinite(v)and v>=0 for v in loads.values()),'invalid GPU profile')
   require(row['resident_layers']==fixed and all(loads[l]==0 for l in fixed),'resident layer materialized or mapping changed')
   require(all(loads[l]>0 for l in set(spec['layers'])-set(fixed)),'pageable layer materialization absent')
   require(len(row['actual_ids'])==len(set(row['actual_ids']))==len(row['input_starts'])==len(row['input_counts']),'invalid actual IDs/positions')
   require(all(type(v)is int and v>=0 for v in row['input_starts'])and all(type(v)is int and v>0 for v in row['input_counts']),'invalid actual token positions/counts')
   require(len(row['scheduler_fingerprint'])==64 and row['B_rem']>=row['B_act']>=0,'actual scheduler batch state missing')
   if row['phase']=='decode':require(row['B_act']==len(row['actual_ids'])and all(v==1 for v in row['input_counts']),'B_act is not actual pure decode count')
   key=row['scheduler_sequence'];identity={k:row[k]for k in('scheduler_fingerprint','B_act','B_rem','actual_ids','input_starts','input_counts')}
   if key in shared:require(shared[key]==identity,'scheduler/request/token state differs across ranks')
   else:shared[key]=identity
  for d in p['decisions']:
   if d.get('effect')=='next_launch_only':continue
   if d.get('effect')=='prepared_for_next_iteration':require(not fixed and not d['requires_relaunch'],'runtime offload before all local layers pageable')
  close=[x['cleanup']for x in run['interrupted_cleanup']if x['global_rank']==rank][0]
  require(close['all_retirement_tickets_closed']and close['all_sources_closed']and close['remaining_tensor_leases']==0,'pending/retired/VMM cleanup incomplete')
  summary.append(dict(global_rank=rank,resident_layers=fixed,completed_profiles=len(p['profiles']),decisions=len(p['decisions']),decode_launches=w['pager_counters']['decode_launches'],CPU_H2D_copies=w['pager_counters']['h2d_copies']))
 if run.get('controlled_actuation_suspended'):
  require(len(run['controlled_transitions'])==2,'controlled offload/restore pair missing')
  for rr,action in zip(run['controlled_transitions'],('offload','restore')):
   require(sorted(x['global_rank']for x in rr)==list(range(4)),'all4controlled transition receipts required')
   for x in rr:
    require(x['applicable']and x['action']==action and x['after']['version']==x['before']['version']+1,'controlled transition not applied')
    require(len(x['after']['history'])==len(x['before']['history'])+(1 if action=='offload'else -1),'controlled restoration is not LIFO')
 return dict(status='passed',per_rank=summary,shared_scheduler_steps=len(shared),formal_performance_allowed=False,
  scope='target fixed-plan profile semantics/lifecycle; all-U/mixed/all-P/offload/restore/relaunch GPU coverage still required before formal performance')
