"""Four-rank PP-aware diagnostic aggregation. Stage sums are NOT E2E latency."""
import argparse
import math
from pathlib import Path
import statistics
from .hybrid_contract import *

def aggregate(manifests,configured_batch):
 require(len(manifests)==4,'all4rank traces required');byrank={m['global_rank']:m for m in manifests}
 require(set(byrank)==set(range(4)),'unique4rank traces required');tables=[]
 for rank in range(4):
  m=byrank[rank];require(m['status']=='completed'and m['mode']=='figure6'and m['numeric_copy_hooks']is False,'numeric/failed trace cannot supply timing')
  require(m['pp_rank']==rank//2 and m['tp_rank']==rank%2,'wrong stage/TP identity');rows={}
  for step in m['steps']:
   b=step['batch'];key=(step['round'],b['semantic_key'])
   require(key not in rows and step['status']=='completed'and step['root_calls']==1,'duplicate semantic work/failed root')
   require(math.isfinite(step['forward_gpu_ms'])and step['forward_gpu_ms']>0,'GPU stage event missing')
   require(b['scheduled_requests']==len(b['requests'])>0 and b['scheduled_requests']<=configured_batch,'wrong actual request count')
   require(b['scheduled_tokens']==sum(r['query_tokens']for r in b['requests'])==step['actual_tokens']<=step['padded_tokens'],'invalid actual/padded rows')
   require(b['decode_active']==sum(not r['is_prefilling']for r in b['requests'])and b['pure_decode']==all(not r['is_prefilling']for r in b['requests']),'wrong actual decode batch')
   require(all(r['query_tokens']==1 for r in b['requests']if not r['is_prefilling']),'multitoken decode unsupported');rows[key]=step
  tables.append(rows)
 require(all(set(t)==set(tables[0])for t in tables),'PP stages/TP replicas executed different semantic work')
 rows=[]
 for key in tables[0]:
  steps=[t[key]for t in tables];meta=steps[0]['batch']
  require(all(s['batch']==meta for s in steps),'same semantic digest but different actual requests/positions')
  stage=[max(steps[0]['forward_gpu_ms'],steps[1]['forward_gpu_ms']),max(steps[2]['forward_gpu_ms'],steps[3]['forward_gpu_ms'])]
  rows.append(dict(round=key[0],semantic_key=key[1],pure_decode=meta['pure_decode'],B_act=meta['decode_active'],
   stage_max_TP_ms=stage,stage_service_sum_ms=sum(stage),slowest_stage_ms=max(stage),
   local_step_ids=[s['step']for s in steps],requests=meta['requests'],
   worker_host_execute_ns=[s.get('worker_host_execute_ns')for s in steps],
   PP_host_calls=[s.get('PP_host_calls',[])for s in steps],PP_sample_host_calls=[s.get('PP_sample_host_calls',[])for s in steps]))
 decode=[r for r in rows if r['pure_decode']];require(decode,'no actual pure decode steps')
 return dict(status='diagnostic_aggregated',topology=dict(TP=2,PP=2,EP=2,world_size=4),configured_batch=configured_batch,
  actual_steps=len(rows),decode_iterations=len(decode),prefill_or_mixed_steps=len(rows)-len(decode),
  mean_actual_active_batch=statistics.mean(r['B_act']for r in decode),
  mean_stage_service_sum_ms=statistics.mean(r['stage_service_sum_ms']for r in decode),
  mean_slowest_stage_ms=statistics.mean(r['slowest_stage_ms']for r in decode),rows=rows,
  metric='TP max within each stage, stage sum is compute/pager service diagnostic; does not include PP link or pipeline overlap and is NOT E2E forward latency',
  alignment='actual request/input positions semantic_key, never local call ordinal across PP stages',
  primary_E2E='separate same4rank completed batch wall; never subtract cross-device timestamps',formal_performance_allowed=False)

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 run=read(a.run/'run.json');require(run['status']=='completed'and run['purpose']=='figure6','incomplete/non Figure6 run');ms=[]
 for ref in run['capture']:
  path=a.run/'capture'/('rank'+str(ref['global_rank']))/'manifest.json';require(sha(path)==ref['sha256'],'collector manifest changed');ms.append(read(path))
 r=aggregate(ms,run['engine_config']['max_num_seqs']);r.update(source_id=run['source_id'],checkpoint=run['checkpoint'],engine_config=run['engine_config'],mode=run['mode'],
  fenced_batch_wall=[dict(round=x['round'],API_seconds=x['offline_batch_API_seconds'],all_rank_completed_seconds=x['all_rank_completed_seconds'])for x in run['rounds']])
 save(a.output,r);print('PP2_DIAGNOSTIC_AGGREGATED_NOT_E2E_FORWARD',r['decode_iterations'])
if __name__=='__main__':main()
