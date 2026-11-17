"""CPU-only Figure6 raw-step aggregation; TP replicas are never added as batches."""
import argparse
import math
from pathlib import Path
import statistics
from .ep2_contract import *

def aggregate(manifests,configured_batch):
 require(len(manifests)==2,'both TP ranks required');byrank={m['tp_rank']:m for m in manifests}
 require(set(byrank)=={0,1},'duplicate/missing TP rank')
 for m in manifests:
  require(m['status']=='completed'and m['mode']=='figure6'and m['numeric_copy_hooks']is False,'numeric/synchronous collector cannot supply Figure6 timings')
 tables=[]
 for rank in(0,1):
  rows={}
  for step in byrank[rank]['steps']:
   key=(step['round'],step['step']);require(key not in rows and step['status']=='completed','duplicate/failed model step')
   require(step['root_calls']==1 and math.isfinite(step['forward_gpu_ms'])and step['forward_gpu_ms']>0,'real full-root GPU forward timing missing')
   b=step['batch'];require(b['scheduled_tokens']==sum(r['query_tokens']for r in b['requests']),'token counts differ')
   require(b['scheduled_requests']==len(b['requests'])>0 and step['actual_tokens']==b['scheduled_tokens'],'actual batch geometry differs')
   require(b['decode_active']==sum(not r['is_prefilling']for r in b['requests']),'B_act inferred incorrectly')
   require(b['pure_decode']==all(not r['is_prefilling']for r in b['requests']),'incorrect pure decode phase')
   require(all(r['query_tokens']==1 for r in b['requests']if not r['is_prefilling']),'multitoken decode unsupported')
   require(b['scheduled_requests']<=configured_batch,'actual scheduler batch exceeds configured limit')
   require(step['actual_tokens']<=step['padded_tokens'],'invalid actual/padded row counts');rows[key]=step
  tables.append(rows)
 require(set(tables[0])==set(tables[1]),'different rank model-step coverage')
 rows=[]
 for key in sorted(tables[0]):
  a,b=tables[0][key],tables[1][key]
  require(a['batch']==b['batch']and a['actual_tokens']==b['actual_tokens']and a['padded_tokens']==b['padded_tokens'],'TP ranks scheduled different requests/positions or padding')
  meta=a['batch'];rows.append(dict(round=key[0],step=key[1],semantic_key=meta['semantic_key'],
    pure_decode=meta['pure_decode'],actual_decode_active_batch=meta['decode_active'],scheduled_requests=meta['scheduled_requests'],
    actual_tokens=a['actual_tokens'],padded_tokens=a['padded_tokens'],max_rank_forward_gpu_ms=max(a['forward_gpu_ms'],b['forward_gpu_ms']),
    per_rank_forward_ms=[a['forward_gpu_ms'],b['forward_gpu_ms']],
    host_execute_submit_ns=[a['host_execute_end_ns']-a['host_execute_start_ns'],b['host_execute_end_ns']-b['host_execute_start_ns']],
    host_prepare_inputs_ns=[a['host_prepare_inputs_ns'],b['host_prepare_inputs_ns']],
    host_sample_submit_ns=[a['host_sample_submit_ns'],b['host_sample_submit_ns']],requests=meta['requests']))
 decode=[r for r in rows if r['pure_decode']];require(decode,'no actual pure decode iterations; cannot substitute configured batch')
 return dict(status='diagnostic_aggregated',configured_batch=configured_batch,actual_steps=len(rows),decode_iterations=len(decode),
   prefill_or_mixed_steps=len(rows)-len(decode),mean_forward_ms=statistics.mean(r['max_rank_forward_gpu_ms']for r in decode),
   mean_actual_active_batch=statistics.mean(r['actual_decode_active_batch']for r in decode),rows=rows,
   metric='per iteration max of2 local model-root CUDA-event spans; all32layers+TP/EP collectives/paging waits; not summed PP stages or global GPU timestamps',
   excludes_from_forward='CPU input preparation, sampler/logprob generation, output copies, frontend/RPC and per-batch completion fence; these are separately recorded',
   formal_performance_allowed=False,scope='Figure6 diagnostic extension on pinned TP2/PP1/EP2; not unprofiled E2E n5')

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 run=read(a.run/'run.json');require(run['status']=='completed'and run['purpose']=='figure6','incomplete/wrong actual run')
 refs=run['capture'];manifests=[]
 for ref in refs:
  path=a.run/'capture'/('rank'+str(ref['tp_rank']))/'manifest.json';require(sha(path)==ref['sha256'],'collector manifest differs');manifests.append(read(path))
 result=aggregate(manifests,run['engine_config']['max_num_seqs'])
 result.update(source_id=run['source_id'],engine_config=run['engine_config'],mode=run['mode'],checkpoint=run['checkpoint'],
  input_sha256=sha(a.run/'run.json'),fenced_batch_wall=[dict(round=r['round'],API_seconds=r['offline_batch_API_seconds'],all_rank_completed_seconds=r['all_rank_completed_seconds'])for r in run['rounds']])
 save(a.output,result);print('FIGURE6_DIAGNOSTIC_AGGREGATED',result['decode_iterations'])
if __name__=='__main__':main()

