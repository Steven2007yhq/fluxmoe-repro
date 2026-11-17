"""CPU-only full semantic logits/KV/lifecycle audit; no tolerance override."""
import math
from pathlib import Path
import numpy as np
from .ep2_contract import *
from .ep2_kv import audit_kv

def load_logits(directory):
 directory=Path(directory);manifests=[];ranks={}
 for path in sorted((directory/'capture').glob('rank*/manifest.json')):
  m=read(path);require(m['status']=='completed'and m['mode']=='correctness'and m['numeric_copy_hooks']is True,'incomplete/wrong capture mode')
  rank=m['tp_rank'];require(rank not in ranks,'duplicate rank archive');values={}
  for item in m['logits']:
   p=path.parent/item['filename'];require(sha(p)==item['sha256'],'full logits file SHA256 differs');array=np.load(p,allow_pickle=False)
   require(list(array.shape)==item['shape']and array.shape==(len(item['labels']),32000)and np.isfinite(array).all(),'invalid full vocabulary capture')
   for i,label in enumerate(item['labels']):
    if not label['score']:continue
    key=(label['round'],label['ordinal'],label['input_position']);require(key not in values,'duplicate scored semantic row')
    values[key]=array[i].copy()
  ranks[rank]=values;manifests.append(dict(path=str(path),sha256=sha(path)))
 require(set(ranks)=={0,1},'both complete TP-rank logits archives required')
 require(set(ranks[0])==set(ranks[1]),'TP-rank semantic coverage differs')
 require(all(np.array_equal(ranks[0][k],ranks[1][k])for k in ranks[0]),'full-vocab all-gather results differ across TP ranks')
 return ranks[0],manifests

def compare_values(x,y):
 require(set(x)==set(y),'different same-request/token-position coverage')
 failures=[]
 for key in sorted(x):
  a,b=x[key],y[key];diff=np.abs(a.astype(np.float64)-b.astype(np.float64));bad=diff>ATOL+RTOL*np.abs(a.astype(np.float64))
  require(a.shape==b.shape and np.isfinite(a).all()and np.isfinite(b).all(),'nonfinite/different logits geometry')
  if bad.any():failures.append(dict(key=list(key),bad_values=int(bad.sum()),max_abs_error=float(diff.max())))
 return dict(status='failed'if failures else'passed',rows=len(x),failures=failures,max_abs_error=max((f['max_abs_error']for f in failures),default=0.),atol=ATOL,rtol=RTOL)

def requests_equal(a,b):
 require(len(a)==len(b),'output request count differs');errors=[]
 for i,(left,right)in enumerate(zip(a,b)):
  for field in('prompt_token_ids','token_ids','finished','finish_reason','stop_reason'):
   if left.get(field)!=right.get(field):errors.append(f'request{i}: '+field)
  for field in('logprobs','prompt_logprobs'):
   if field not in left or field not in right:errors.append(f'request{i}: missing '+field);continue
   if len(left[field])!=len(right[field]):errors.append(f'request{i}: '+field+' length');continue
   for p,(x,y)in enumerate(zip(left[field],right[field])):
    if x is None and y is None and p==0 and field=='prompt_logprobs':continue
    if not isinstance(x,(int,float))or not isinstance(y,(int,float))or not(math.isfinite(x)and math.isfinite(y))or abs(x-y)>ATOL+RTOL*abs(x):errors.append(f'request{i}: '+field+':'+str(p))
 return dict(status='failed'if errors else'passed',errors=errors)

def memory_checks(directory,run):
 snapshots=[json.loads(line)for line in(Path(directory)/'resources.jsonl').read_text().splitlines()]
 require(len(snapshots)>=3 and all(not s['foreign']for s in snapshots),'missing resource samples or unrelated GPU task')
 observed={p['pid']for s in snapshots for p in s['processes']};summary=[]
 for worker in run['final_workers']:
  rank=worker['tp_rank'];load=worker['loading'];mem=worker['runtime_memory'];require(mem['pid']in observed,'worker missing from resource evidence')
  for k in('driver_total_bytes','torch_peak_allocated_bytes','torch_peak_reserved_bytes','cpu_max_rss_bytes'):
   require(type(mem[k])is int and mem[k]>0,'missing runtime memory '+k)
  require(mem['torch_peak_allocated_bytes']<=mem['torch_peak_reserved_bytes']<mem['driver_total_bytes'],'invalid Torch/driver peak relation')
  require('unavailable'not in mem['pinned_torch_allocator'],'pinned allocator evidence unavailable')
  if run['mode']=='paged':
   from .ep2_contract import placement
   p=placement(rank);m=worker['pager_memory']
   require(m['pinned_host_expert_bytes']==m['host_expert_budget_bytes']==p['cpu_budget_bytes'],'incorrect rank-local exact CPU budget')
   require(m['vmm_physical_bytes']>0 and m['compressed_device_source_bytes']>0,'native/VMM allocations unobserved')
   require(m['decoder']=='packed'and m['preparation_backend']=='native'and all(v==0 for v in m['stream_priorities'].values()),'wrong decoder/CPU preparation/stream priority')
  if run['mode']!='resident':require(mem['cpu_max_rss_bytes']>=load['cpu_restore_backup_bytes']>0,'CPU backup memory evidence invalid')
  summary.append(dict(tp_rank=rank,memory=mem,pager=worker.get('pager_memory')))
 return dict(status='passed',per_rank=summary,snapshots=len(snapshots),driver_peak_scope='1Hz sampled device/process use, approximate; not Torch-only or exact native peak')

def single(directory):
 directory=Path(directory);run=read(directory/'run.json');require(run['status']=='completed'and run['purpose']=='correctness','real correctness run not completed')
 require(run['formal_performance_allowed']is False,'original diagnostic flag was changed')
 require(run.get('activation_enabled')is True,'all99position layer diagnostics required for this candidate gate')
 require(run['tolerances']==dict(logits_atol=ATOL,logits_rtol=RTOL,attention_atol=ATTENTION_ATOL,attention_rtol=ATTENTION_RTOL,KV='bitwise'),'correctness tolerance changed')
 values,manifest=load_logits(directory);expected=set();errors=[];maximum=0.;count=0
 require(len(run['rounds'])==2,'two complete batches required')
 for rr in run['rounds']:
  r=rr['round'];requests=rr['requests'];admission=rr['admission']['requests']
  require(len(requests)==len(admission)==len(run['token_prompts']),'registered workload coverage differs')
  require(len(rr['worker_progress'])==2,'both worker progress records required')
  for worker in rr['worker_progress']:
   require(worker['round']==r and worker['requests']==admission,'actual worker admission differs')
   require(worker['progress']=={tag['internal_id']:len(tag['prompt_token_ids'])+run['output_tokens']-1 for tag in admission},'worker did not consume exact complete token history')
  for i,(request,tag)in enumerate(zip(requests,admission)):
   require(tag['ordinal']==i and request['request_id']==tag['external_id']and request['prompt_token_ids']==tag['prompt_token_ids'],'output/admission identity differs')
   require(request['finished']is True and request['finish_reason']=='length'and len(request['token_ids'])==run['output_tokens'],'actual output budget differs')
   boundary=len(request['prompt_token_ids'])-1
   for pos in range(boundary+run['output_tokens']):
    key=(r,i,pos);expected.add(key);require(key in values,'missing actual scored position')
    a=values[key].astype(np.float64);shift=float(a.max());logp=a-shift-math.log(float(np.exp(a-shift).sum()))
    if pos<boundary:target=request['prompt_token_ids'][pos+1];saved=request['prompt_logprobs'][pos+1]
    else:
     j=pos-boundary;target=request['token_ids'][j];saved=request['logprobs'][j]
     require(int(a.argmax())==target,'full logits argmax differs from actual emitted token')
    e=abs(float(logp[target])-saved);maximum=max(maximum,e);count+=1
    if e>ATOL+RTOL*abs(saved):errors.append('serialized probability/semantic mapping failed '+str(key))
 require(set(values)==expected,'complete registered scored-token coverage changed')
 if run['workload_sha256']=='fixed-pinned-three-prompt-v1'and run['output_tokens']==8:require(len(expected)==698,'original349row workload coverage changed')
 kv=audit_kv(run['KV_evidence'],run['initial_workers'],run['final_workers'])
 from .ep2_reference_audit import audit_reference_samples
 refs=audit_reference_samples(directory,run)
 if kv['status']!='passed':errors.extend(kv['errors'])
 if refs['status']!='passed':errors.extend(refs['errors'])
 replay=compare_values({(0,i,p):v for(r,i,p),v in values.items()if r==0},{(0,i,p):v for(r,i,p),v in values.items()if r==1})
 if replay['status']!='passed':errors.append('repeated complete logits differ')
 clean=requests_equal(run['rounds'][0]['requests'],run['uninstrumented_requests'])
 if clean['status']!='passed':errors.extend(clean['errors'])
 for worker in run['initial_workers']:
  rank=worker['tp_rank'];load=worker['loading'];require(load['topology']==dict(tp=2,pp=1,dp=1,ep=2,tp_rank=rank,ep_rank=rank,expert_internal_tp=1),'actual topology differs')
  require([x['global_layer']for x in load['mapping']]==list(range(32)),'incomplete model-layer map')
  require(load['independent_raw_oracle_verified']and len(load['expert_weights'])==32 and len(load['dense_TP_hashes'])==163,'independent TP dense/expert hashes missing')
 for name in('teardown','interrupted_cleanup'):require(len(run[name])==2,'two-rank lifecycle records required')
 for item in run['teardown']:require(item['closed']and not item['errors'],'unclean final teardown')
 if run['mode']in('paged','stream_reference'):
  for probe in run['interrupted_cleanup']:
   require(probe['applicable']and probe['exception_observed']and probe['adapter_failed']and not probe['adapter_active'],'full-model interrupted acquire path missing')
   close=probe['cleanup'];require(close['closed']and close['expert_parameters_on_CPU'],'restore/close incomplete')
   if run['mode']=='paged':require(close['pager_closed']and close['arenas_checked']==2 and close['sources_checked']>0 and close['all_arenas_closed']and close['all_sources_closed']and close['remaining_tensor_leases']==0,'VMM/source lifecycle failed')
 memory=memory_checks(directory,run)
 return dict(status='failed'if errors else'passed',errors=errors,run=run,values=values,
    summary=dict(status='failed'if errors else'passed',errors=errors,semantic_rows=len(values),target_logprobs=count,max_logprob_reconstruction_error=maximum,KV=kv,raw_reference=refs,replay=replay,clean_replay=clean,memory=memory,input_sha256=sha(directory/'run.json'),manifests=manifest))

def supervisor_check(control,run,name):
 started=read(Path(control)/'sequence.started.json');finished=read(Path(control)/(name+'.finished.json'));process=read(Path(control)/(name+'.process.json'))
 require(started['runner_sha256']==sha(Path(__file__).resolve().parent.parent.parent/'toolkit/frozen_sequence_runner_v2.py'),'unknown supervisor source')
 require(finished['status']=='completed'and finished['returncode']==0 and process['pid']==run['pid'],'failed/unowned supervisor phase')
 require(finished['started_unix']<=run['started_unix']<=run['finished_unix']<=finished['finished_unix'],'run not enclosed by owned phase')
 return dict(status='passed',phase=name,ownership='frozen supervisor verifies matching PGID/SID and no remaining children before returncode0')

def audit_pair(reference,paged,output,control):
 a,b=single(reference),single(paged);x,y=a['run'],b['run']
 require(x['source_id']==y['source_id']==source_id(),'audit must use the exact candidate source snapshot')
 require(x['mode']in('resident','stream_reference')and y['mode']=='paged','explicit reference/paged modes required')
 ownership=[supervisor_check(control,x,'reference'),supervisor_check(control,y,'paged')]
 for key in('source_id','checkpoint','engine_config','sampling','token_prompts','libraries','vllm_source_contract','batch_protocol','tolerances','output_tokens','workload_sha256'):require(x[key]==y[key],'A/B identity mismatch: '+key)
 # Compare physical cache geometry on each rank as well as declared budget.
 for rank in(0,1):
  ca=[w['kv_cache']for w in x['initial_workers']if w['tp_rank']==rank]
  cb=[w['kv_cache']for w in y['initial_workers']if w['tp_rank']==rank]
  require(len(ca)==len(cb)==1,'unique rank cache evidence required')
  for key in('tensor_bytes','num_blocks'):require(ca[0][key]==cb[0][key],'A/B actual cache geometry differs: '+key)
 from .ep2_layer_audit import compare as layer_compare
 layers={f'round{r}':layer_compare(Path(reference)/f'activation-round{r}',Path(paged)/f'activation-round{r}')for r in(0,1)}
 comparisons={f'round{r}':compare_values({k:v for k,v in a['values'].items()if k[0]==r},{k:v for k,v in b['values'].items()if k[0]==r})for r in(0,1)}
 outputs={f'round{r}':requests_equal(x['rounds'][r]['requests'],y['rounds'][r]['requests'])for r in(0,1)}
 passed=all(v['status']=='passed'for v in[a,b,*comparisons.values(),*outputs.values(),*layers.values()])
 evidence={str(p.resolve()):sha(p)for folder in(reference,paged,control)for p in Path(folder).rglob('*')if p.is_file()and p.suffix in('.json','.jsonl','.npy','.npz')}
 result=dict(correctness_status='passed'if passed else'failed',formal_performance_allowed=False,
   figure6_diagnostic_allowed=passed,reference_mode=x['mode'],true_resident_comparison_completed=passed and x['mode']=='resident',
   source_id=x['source_id'],checkpoint=x['checkpoint'],engine_config=x['engine_config'],libraries=x['libraries'],token_prompts=x['token_prompts'],output_tokens=x['output_tokens'],
   expected_emitted_tokens=emitted_tokens(y['uninstrumented_requests']),
   scope='real TP2/PP1/EP2 exact registered workload correctness; NOT a n5 performance gate',reference=a['summary'],paged=b['summary'],comparisons=comparisons,outputs=outputs,
   layer_comparisons=layers,ownership=ownership,evidence=evidence,reason='formal n5 needs a separate measurement approval gate; stream_reference never represents full resident')
 save(output,result);return result

def main():
 import argparse,traceback
 p=argparse.ArgumentParser()
 for name in('reference','paged','control','output'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args()
 try:r=audit_pair(a.reference,a.paged,a.output,a.control)
 except BaseException as e:
  if not a.output.exists():save(a.output,dict(correctness_status='failed',formal_performance_allowed=False,figure6_diagnostic_allowed=False,error=repr(e),traceback=traceback.format_exc()))
  raise
 require(r['correctness_status']=='passed','target correctness failed; preserve original gate false')
if __name__=='__main__':main()

