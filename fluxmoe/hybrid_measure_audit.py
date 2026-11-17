"""CPU recomputation of five fresh processes/config; never a profiler result."""
import argparse
import math
from pathlib import Path
import statistics
from .hybrid_contract import *
from .hybrid_audit import memory_checks,supervisor_check

def validate_run(directory,gate,control,name):
 directory=Path(directory);r=read(directory/'run.json')
 require(r['status']=='completed'and r['purpose']=='measurement'and r['formal_performance_allowed']is True,'unprofiled target measurement incomplete')
 require(r['mode']in('resident','paged')and r['activation_enabled']is False,'invalid measurement mode/hooks')
 require('capture'not in r and 'KV_evidence'not in r and not r['activation_traces'],'diagnostic capture found in timed process')
 require(r['source_id']==source_id(),'measurement must use exact frozen candidate')
 for key in('source_id','selected_GPUs','checkpoint','engine_config','libraries','token_prompts','output_tokens'):
  require(r[key]==gate[key],'measurement/gate identity mismatch: '+key)
 require(r['sampling']==gate['expected_measurement_sampling'],'different timing sampler')
 ownership=supervisor_check(control,r,name)
 for key in('measurement_ready','measurement_ready_after'):
  require(sorted(x['global_rank']for x in r[key])==list(range(4))and all(x['numeric_and_scheduler_hooks_absent']and not x['profiler_active']for x in r[key]),'numeric/profiler hooks active')
 require(len(r['rounds'])==3,'three measured batches/process required')
 walls=[];apis=[];tokens=0
 for rr in r['rounds']:
  require(not rr['worker_progress'],'scheduler collector must be absent')
  require(emitted_tokens(rr['requests'])==gate['expected_emitted_tokens'],'actual timed output changed')
  wall,api=rr['all_rank_completed_seconds'],rr['offline_batch_API_seconds']
  require(all(isinstance(x,(int,float))and math.isfinite(x)and x>0 for x in(wall,api))and wall>=api,'invalid completion/API timings')
  walls.append(wall);apis.append(api);tokens+=sum(len(x['token_ids'])for x in rr['requests'])
 require(emitted_tokens(r['uninstrumented_requests'])==gate['expected_emitted_tokens'],'clean output changed')
 require(sorted(x['global_rank']for x in r['teardown'])==list(range(4))and all(x['closed']and not x['errors']for x in r['teardown']),'unclean measurement exit')
 require(sorted(x['global_rank']for x in r['final_workers'])==list(range(4)),'missing/duplicate rank')
 expected={x['global_rank']:x['memory']['GPU_uuid']for x in gate['paged']['memory']['per_rank']}
 for worker in r['final_workers']:
  rank=worker['global_rank'];spec=rank_spec(rank);load=worker['loading'];counts=worker['forward_counts']
  require({key:load[key]for key in('expert_weights','dense_TP_hashes','mapping','topology')}==gate['expected_loads'][str(rank)],'fresh measured weights/topology differ from verified correctness')
  require([x['global_layer']for x in load['mapping']]==spec['layers']and len(load['dense_TP_hashes'])==83 and load['independent_raw_oracle_verified'],'wrong stage/weight layout')
  require(worker['runtime_memory']['GPU_uuid']==expected[rank],'different physical GPU placement')
  require(counts['started']==counts['completed']>0 and counts['failed']==0,'failed stage forward')
  if r['mode']=='paged':require(worker['pager_counters']['trace_events_dropped']==0 and worker['pager_memory']['materialization_diagnostic']is False and worker['pager_memory']['hot_path_timing_events_enabled']is False and worker['pager_memory']['trace_recording_enabled']is False,'pager materialization/timing profiler active')
 mem=memory_checks(directory,r)
 return dict(name=name,pid=r['pid'],mode=r['mode'],repeat=int(name.split('-')[0]),completed_batch_seconds=walls,API_batch_seconds=apis,
  mean_completed_batch_seconds=statistics.mean(walls),output_tokens=tokens,output_tokens_per_second=tokens/sum(walls),
  ownership=ownership,memory=mem,raw_run_sha256=sha(directory/'run.json'))

def aggregate(rows):
 require(len(rows)==10 and len({r['pid']for r in rows})==10,'ten NEW independent process identities required')
 by={(r['repeat'],r['mode']):r for r in rows}
 require(len(by)==10 and set(by)=={(i,m)for i in range(5)for m in('resident','paged')},'complete n5/config matrix required')
 stats={}
 for mode in('resident','paged'):
  group=[by[i,mode]for i in range(5)]
  stats[mode]=dict(independent_processes=5,batches_per_process=3,
   mean_completed_batch_seconds=statistics.mean(r['mean_completed_batch_seconds']for r in group),
   SD_process_mean_seconds=statistics.stdev(r['mean_completed_batch_seconds']for r in group),
   mean_output_tokens_per_second=statistics.mean(r['output_tokens_per_second']for r in group),
   SD_process_output_tokens_per_second=statistics.stdev(r['output_tokens_per_second']for r in group))
 ratios=[by[i,'resident']['mean_completed_batch_seconds']/by[i,'paged']['mean_completed_batch_seconds']for i in range(5)]
 return dict(status='raw_n5_recomputed',per_mode=stats,paired_speedup=ratios,geomean_paired_speedup=statistics.geometric_mean(ratios),
  uncertainty='sample SD across5 independent processes;15 correlated batches are not15 independent samples',
  timing='offline batch pause/enqueue/wait API and all4rank completion fence; excludes CPU preparation, initialization, warmup, exports and cleanup',
  not_online_TTFT_ITL_TPOT_P99=True,rows=rows)

def main():
 p=argparse.ArgumentParser()
 for name in('experiment','gate','output'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();gate=read(a.gate);require(gate.get('formal_performance_allowed')is True and gate.get('local_recompute'),'separate post-local-audit gate required')
 rows=[validate_run(a.experiment/f'{i}-{m}',gate,a.experiment/'control',f'{i}-{m}')for i in range(5)for m in('resident','paged')]
 r=aggregate(rows);r.update(source_id=source_id(),gate_sha256=sha(a.gate),engine_config=gate['engine_config']);save(a.output,r);print('FOUR_GPU_N5_RAW_RECOMPUTED')
if __name__=='__main__':main()
