"""Between-launch request/history contract and timing accounting (pure CPU).

No hot KV pool resize. Reconstruction prefill is recorded explicitly. This
module never launches a process; next workload/plan is consumed by paper_run.
"""
from .hybrid_contract import *

def checkpoint_requests(original,previous=None,completed=None,launch=0):
 require(0<=launch<41,'paper emulation is bounded to41 launches')
 require(original and len({r['logical_id']for r in original})==len(original),'unique logical request IDs required')
 old={r['logical_id']:r for r in previous or[]};done={r['logical_id']:r for r in completed or[]}
 require(len(done)==len(completed or[])and set(done)<=set(old),'unknown or duplicate completed history')
 rows=[]
 for r in original:
  require(set(r)=={'logical_id','prompt_token_ids','output_budget'}and 0<r['output_budget']<=4096,'explicit original prompt/output budget required');prompt_hash(r['prompt_token_ids'])
  hist=[]
  if r['logical_id']in old:
   pr=old[r['logical_id']];require(pr['original_prompt_token_ids']==r['prompt_token_ids']and pr['output_budget']==r['output_budget'],'original request changed')
   hist=list(pr['generated_token_ids'])
   if r['logical_id']in done:
    comp=done[r['logical_id']];require(comp['prompt_token_ids']==pr['reconstructed_prompt_token_ids'],'actual preceding prompt differs from checkpoint')
    hist+=list(comp['token_ids'])
  require(len(hist)<=r['output_budget'],'generated history exceeds original total output budget')
  ids=r['prompt_token_ids']+hist;prompt_hash(ids)
  rows.append(dict(logical_id=r['logical_id'],original_prompt_token_ids=r['prompt_token_ids'],generated_token_ids=hist,
   reconstructed_prompt_token_ids=ids,output_budget=r['output_budget'],remaining_output_tokens=r['output_budget']-len(hist),
   next_generated_ordinal=len(hist),next_logit_input_position=len(ids)-1,
   replayed_original_prompt_tokens=len(r['prompt_token_ids']),reconstruction_extra_tokens=len(hist),launch=launch))
 return rows

def global_position(row,local_input_position):
 require(type(local_input_position)is int and local_input_position>=0,'invalid actual input position')
 # The reconstructed prompt is the ENTIRE original prefix; no offset/BOS is added.
 return dict(logical_id=row['logical_id'],input_position=local_input_position,
  recomputed=local_input_position<len(row['reconstructed_prompt_token_ids'])-1,
  generated_ordinal=local_input_position-len(row['original_prompt_token_ids'])+1)

def timing_totals(launches):
 require(1<=len(launches)<=41,'bounded launch list required');paper_seconds=wall=0;new=0
 for i,row in enumerate(launches):
  require(row['launch']==i,'missing/reordered launch')
  fields=('CPU_cache_seconds','initialize_seconds','original_prefill_seconds','reconstruction_prefill_seconds','decode_seconds','teardown_seconds','other_overhead_seconds','true_launch_wall_seconds')
  require(all(isinstance(row[k],(int,float))and row[k]>=0 for k in fields),'nonnegative separate phase times required')
  require(row['paper_decode_new_tokens']==row['actual_new_tokens'],'paper metric cannot count reconstructed prefix tokens')
  require(row['true_launch_wall_seconds']>=row['decode_seconds'],'wall cannot be shorter than decode')
  # Phase clocks can overlap; do not sum them to manufacture actual wall time.
  paper_seconds+=row['decode_seconds'];new+=row['actual_new_tokens'];wall+=row['true_launch_wall_seconds']
 return dict(actual_new_tokens=new,paper_decode_seconds=paper_seconds,paper_decode_tokens_per_second=new/paper_seconds if paper_seconds else None,
  true_sum_launch_wall_seconds=wall,true_sum_launch_tokens_per_second=new/wall if wall else None,
  excluded_from_paper_decode=['CPU cache prepare','model initialization/relaunch','original/reconstruction prefill','teardown','scheduler signal IO/other frontend time outside decode spans'],
  caveat='paper-style aggregate is optimistic, fixed-KV-per-launch emulation; true experiment wall also needs interlaunch gaps; no online TTFT/ITL/P99',formal_performance_allowed=False)
