"""Pinned V2 request/scheduler capture plus PP-stage forward CUDA events.

Correctness mode captures full logits by actual InputBatch IDs/positions.
Figure6 mode has no logits/KV/activation copies and no per-step device fence.
No CUDA or vLLM imports at module import time.
"""
import functools
import hashlib
import inspect
import json
import os
import socket
from pathlib import Path
import time
from .hybrid_contract import Alignment,require,sha,save,rank_spec

class PatchStack:
 def __init__(self):self.entries=[]
 def replace(self,obj,name,value):
  old=obj.__dict__.get(name);had=name in obj.__dict__;original=getattr(obj,name)
  setattr(obj,name,value);self.entries.append((obj,name,had,old));return original
 def close(self):
  errors=[]
  for obj,name,had,old in reversed(self.entries):
   try:
    if had:setattr(obj,name,old)
    else:delattr(obj,name)
   except BaseException as exc:errors.append(repr(exc))
  self.entries=[]
  require(not errors,'method restore failed: '+str(errors))

class SchedulerCapture:
 def __init__(self,worker,directory,global_rank,mode,max_steps=10000,max_logit_bytes=256*2**20):
  require(mode in('correctness','figure6'),'unknown collector mode')
  self.runner=worker.model_runner;self.model=self.runner.get_model();self.rank=global_rank;self.spec=rank_spec(global_rank);self.mode=mode
  require(type(self.runner).__module__=='vllm.v1.worker.gpu.model_runner','exact pinned V2 runner required')
  require(getattr(self.runner,'batch_sharder',None)is None,'batch-sharded sampling unsupported')
  self.path=Path(directory)/('rank'+str(global_rank));self.path.mkdir(parents=True,exist_ok=False)
  self.log=(self.path/'steps.jsonl').open('x');self.patches=PatchStack();self.handles=[];self.alignment=Alignment()
  self.steps=[];self.calls=[];self.current=None;self.generation=False;self.max_steps=max_steps;self.byte_cap=max_logit_bytes;self.logit_bytes=0
  self.round_steps=0;self.rounds=[];self.closed=False;self.finished_ids=set()
  try:self.install()
  except BaseException as original:
   try:self.restore()
   except BaseException as exc:original.add_note('partial collector restore: '+repr(exc))
   finally:self.log.close()
   raise
 def emit(self,event,**data):
  self.log.write(json.dumps(dict(event=event,global_rank=self.rank,tp_rank=self.spec['tp_rank'],pp_rank=self.spec['pp_rank'],unix_ns=time.time_ns(),monotonic_ns=time.perf_counter_ns(),**data),allow_nan=False)+'\n');self.log.flush()
 def begin_round(self,round_id,requests):
  require(self.current is None,'model step remains active')
  self.alignment.begin(round_id,requests);self.round_steps=0;self.finished_ids=set();self.emit('round_begin',round=round_id,requests=requests)
 def end_round(self):
  require(self.current is None,'sample/execute step not fully finalized')
  row=self.alignment.finish();self.rounds.append(row);self.emit('round_end',round=row['round'],progress=row['progress']);return row
 def install(self):
  import torch
  runner=self.runner;patch=self.patches
  original=runner.execute_model
  @functools.wraps(original)
  def execute(*args,**kwargs):
   bound=inspect.signature(original).bind(*args,**kwargs);bound.apply_defaults();sched=bound.arguments['scheduler_output']
   finished=sorted(getattr(sched,'finished_req_ids',set()))
   if self.alignment.round is not None:self.finished_ids.update(set(finished)&set(self.alignment.by_internal))
   if bound.arguments.get('dummy_run',False)or sched.total_num_scheduled_tokens==0:return original(*args,**kwargs)
   require(self.current is None and self.alignment.round is not None,'unregistered or unfinished real scheduler step')
   require(not sched.scheduled_spec_decode_tokens and not sched.preempted_req_ids and not sched.scheduled_cached_reqs.resumed_req_ids,'speculative/preempted/resumed trace unsupported')
   require(len(self.steps)<self.max_steps,'step cap exceeded; never silently drop trace')
   self.current=dict(round=self.alignment.round,step=self.round_steps,scheduler_counts=dict(sched.num_scheduled_tokens),
     scheduler_total=sched.total_num_scheduled_tokens,host_execute_start_ns=time.perf_counter_ns(),status='running',
     scheduler_finished_ids=finished,scheduler_new_ids=[r.req_id for r in getattr(sched,'scheduled_new_reqs',[])],
     scheduler_cached_ids=list(getattr(sched.scheduled_cached_reqs,'req_ids',[])),
     scheduler_cached_computed=list(getattr(sched.scheduled_cached_reqs,'num_computed_tokens',[])),
     scheduler_cached_output_counts=list(getattr(sched.scheduled_cached_reqs,'num_output_tokens',[])),
     remaining_admitted_requests=len(self.alignment.by_internal)-len(self.finished_ids))
   self.round_steps+=1;self.steps.append(self.current);self.emit('execute_begin',**self.current)
   try:
    result=original(*args,**kwargs)
    require('batch'in self.current and self.current.get('root_calls')==1 and self.current['status']!='failed','exactly one successful prepared full-model forward required per real step')
    self.current['host_execute_end_ns']=time.perf_counter_ns();self.emit('execute_submitted',round=self.current['round'],step=self.current['step'])
    return result
   except BaseException as exc:
    self.current.update(status='failed',error=repr(exc));self.emit('execute_failed',round=self.current['round'],step=self.current['step'],error=repr(exc));raise
  patch.replace(runner,'execute_model',execute)
  original_prepare=runner.prepare_inputs
  @functools.wraps(original_prepare)
  def prepare(*args,**kwargs):
   start=time.perf_counter_ns();batch=original_prepare(*args,**kwargs)
   if self.current is not None:
    ids=list(batch.req_ids);counts=[int(x)for x in batch.num_scheduled_tokens];starts=[int(x)for x in batch.num_computed_tokens_np]
    pre=[bool(x)for x in batch.is_prefilling_np]
    meta=self.alignment.batch(ids,starts,counts,pre,self.current['scheduler_counts'])
    require(meta['scheduled_tokens']==batch.num_tokens==self.current['scheduler_total'],'actual token count differs from scheduler')
    require(list(map(int,batch.query_start_loc_np))==[0]+[sum(counts[:i+1])for i in range(len(counts))],'actual query row geometry mismatch')
    semantic=[(r['ordinal'],r['input_start'],r['input_end'])for r in meta['requests']]
    meta['semantic_key']=hashlib.sha256(json.dumps(sorted(semantic)).encode()).hexdigest()
    self.current.update(batch=meta,host_prepare_inputs_ns=time.perf_counter_ns()-start,actual_tokens=int(batch.num_tokens),padded_tokens=int(batch.num_tokens_after_padding))
    self.emit('actual_input_batch',round=self.current['round'],step=self.current['step'],batch=meta,padded_tokens=int(batch.num_tokens_after_padding))
   return batch
  patch.replace(runner,'prepare_inputs',prepare)
  def root_before(module,args,kwargs):
   if self.current is None:return
   require('batch'in self.current,'root model ran before actual InputBatch capture')
   self.current['root_calls']=self.current.get('root_calls',0)+1;self.current['host_forward_start_ns']=time.perf_counter_ns()
   if self.mode=='figure6':
    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    self.current['_events']=(begin,end);begin.record(torch.cuda.current_stream())
  def root_after(module,args,kwargs,output):
   if self.current is None:return
   self.current['host_forward_submit_end_ns']=time.perf_counter_ns()
   if '_events'in self.current:self.current['_events'][1].record(torch.cuda.current_stream())
   if output is None:self.current.update(status='failed',error='root forward failed/returned None')
  self.handles.append(self.model.register_forward_pre_hook(root_before,with_kwargs=True,prepend=True))
  self.handles.append(self.model.register_forward_hook(root_after,with_kwargs=True,always_call=True))
  if self.spec['last_PP']:self.install_logits()
  original_tokens=runner.sample_tokens
  @functools.wraps(original_tokens)
  def tokens(*args,**kwargs):
   start=time.perf_counter_ns()
   try:
    out=original_tokens(*args,**kwargs)
    if self.current is not None:
     self.current.update(host_sample_submit_ns=time.perf_counter_ns()-start,status='completed')
     self.emit('step_completed_submission',round=self.current['round'],step=self.current['step'],host_sample_submit_ns=self.current['host_sample_submit_ns'])
    return out
   except BaseException as exc:
    if self.current is not None:self.current.update(status='failed',error=repr(exc))
    raise
   finally:self.current=None
  patch.replace(runner,'sample_tokens',tokens)
 def install_worker_PP(self,worker,group):
  """Observe existing async PP calls; never wait, replace handles, or sync here."""
  original=worker.execute_model;outer=None
  @functools.wraps(original)
  def execute(*args,**kwargs):
   nonlocal outer
   require(outer is None,'reentrant worker execute unsupported')
   outer=dict(start_ns=time.perf_counter_ns(),PP_calls=[],previous_send_handles=len(getattr(worker,'_pp_send_work',[])))
   try:return original(*args,**kwargs)
   finally:
    outer['end_ns']=time.perf_counter_ns()
    if self.current is not None:
     self.current['worker_host_execute_ns']=outer['end_ns']-outer['start_ns'];self.current['PP_host_calls']=outer['PP_calls']
    self.emit('worker_execute_submission',**outer,scope='host wall including existing PP send-handle waits/irecv/isend submissions; NOT device transfer time')
    outer=None
  self.patches.replace(worker,'execute_model',execute)
  for name in('irecv_tensor_dict','isend_tensor_dict'):
   original_call=getattr(group,name)
   def wrap(fn,name):
    @functools.wraps(fn)
    def call(*args,**kwargs):
     start=time.perf_counter_ns();result=None
     try:
      result=fn(*args,**kwargs);return result
     finally:
      row=dict(operation=name,host_submit_ns=time.perf_counter_ns()-start)
      payload=(args[0]if args else kwargs.get('tensor_dict'))if name=='isend_tensor_dict'else(result[0]if result is not None else None)
      if isinstance(payload,dict):
       row['tensor_metadata']={key:dict(shape=list(value.shape),dtype=str(value.dtype),bytes=value.numel()*value.element_size())for key,value in payload.items()if hasattr(value,'shape')}
      if outer is not None:outer['PP_calls'].append(row)
      self.emit('PP_submission',**row,scope='host call only; async handles remain owned by vLLM')
    return call
   self.patches.replace(group,name,wrap(original_call,name))
  handler=getattr(self.runner,'pp_handler',None);require(handler is not None,'actual V2 PP sampled-token handler required')
  for name in('receive','broadcast','get_prev_sampled_outputs'):
   fn=getattr(handler,name)
   def wrap(fn,name):
    @functools.wraps(fn)
    def call(*args,**kwargs):
     start=time.perf_counter_ns()
     try:return fn(*args,**kwargs)
     finally:
      duration=time.perf_counter_ns()-start
      if self.current is not None:self.current.setdefault('PP_sample_host_calls',[]).append(dict(operation=name,host_submit_ns=duration))
      self.emit('PP_sample_state_submission',operation=name,host_submit_ns=duration,scope='existing PP queue/generation filtering preserved; no explicit wait added')
    return call
   self.patches.replace(handler,name,wrap(fn,name))
 def install_logits(self):
  runner=self.runner;patch=self.patches
  original_sample=runner.sample
  @functools.wraps(original_sample)
  def sample(*args,**kwargs):
   require(not self.generation,'recursive sampler capture');self.generation=True
   try:return original_sample(*args,**kwargs)
   finally:self.generation=False
  patch.replace(runner,'sample',sample)
  original_logits=self.model.compute_logits
  @functools.wraps(original_logits)
  def logits(*args,**kwargs):
   output=original_logits(*args,**kwargs)
   if self.mode=='correctness'and self.generation and self.current is not None:
    labels=[]
    for r in self.current['batch']['requests']:
     labels.append(dict(round=r['round'],ordinal=r['ordinal'],internal_id=r['internal_id'],input_position=r['input_end']-1,
                        role='generation',score=r['input_end']>=r['prompt_len']))
    self.capture_logits(output,labels)
   return output
  patch.replace(self.model,'compute_logits',logits)
  prompt_worker=runner.prompt_logprobs_worker;original_prompt=prompt_worker.compute_prompt_logprobs
  @functools.wraps(original_prompt)
  def prompt(logits_fn,hidden,batch,*args,**kwargs):
   if self.mode!='correctness':return original_prompt(logits_fn,hidden,batch,*args,**kwargs)
   require(self.current is not None,'prompt scoring without registered actual batch');labels=[]
   for r in self.current['batch']['requests']:
    labels.extend(dict(round=r['round'],ordinal=r['ordinal'],internal_id=r['internal_id'],input_position=p,
                  role='prompt',score=p<r['prompt_len']-1)for p in range(r['input_start'],r['input_end']))
   offset=0
   def chunk_logits(values):
    nonlocal offset
    out=logits_fn(values);n=int(values.shape[0]);self.capture_logits(out,labels[offset:offset+n]);offset+=n;return out
   return original_prompt(chunk_logits,hidden,batch,*args,**kwargs)
  patch.replace(prompt_worker,'compute_prompt_logprobs',prompt)
 def capture_logits(self,output,labels):
  require(self.spec['last_PP'],'full logits may only be captured on last PP stage')
  if output is None:raise ValueError('complete TP full-vocabulary logits missing')
  import numpy as np
  array=output.detach().float().cpu().numpy()
  require(array.ndim==2 and array.shape==(len(labels),32000)and np.isfinite(array).all(),'complete full-vocabulary logits/semantic row count mismatch')
  require(self.logit_bytes+array.nbytes<=self.byte_cap,'logit byte cap exceeded; never truncate')
  file=self.path/f'logits-{len(self.calls):06d}.npy'
  with file.open('xb')as f:np.save(f,array,allow_pickle=False)
  self.logit_bytes+=array.nbytes;row=dict(filename=file.name,sha256=sha(file),shape=list(array.shape),labels=labels)
  self.calls.append(row);self.emit('logits_persisted',filename=file.name,sha256=row['sha256'],labels=labels)
 def restore(self):
  errors=[]
  for h in self.handles:
   try:h.remove()
   except BaseException as exc:errors.append(repr(exc))
  self.handles=[]
  try:self.patches.close()
  except BaseException as exc:errors.append(repr(exc))
  require(not errors,'collector restore errors: '+str(errors))
 def finish(self,failed=False):
  require(not self.closed,'collector already closed');self.closed=True;errors=[]
  if self.current is not None or self.alignment.round is not None:failed=True;errors.append('unfinished model/sample/logical round')
  try:self.restore()
  except BaseException as exc:failed=True;errors.append(repr(exc))
  # One completion fence AFTER all measured steps, never between layers/steps.
  events_ready=True
  if self.mode=='figure6':
   try:
    import torch
    torch.cuda.synchronize(self.runner.device)
   except BaseException as exc:
    failed=True;events_ready=False;errors.append('completion fence: '+repr(exc))
  rows=[]
  for step in self.steps:
   row={k:v for k,v in step.items()if not k.startswith('_')}
   if '_events'in step and events_ready:
    try:
     a,b=step['_events'];row['forward_gpu_ms']=a.elapsed_time(b)
    except BaseException as exc:failed=True;errors.append('event elapsed time: '+repr(exc))
   if row.get('status')!='completed':failed=True
   rows.append(row)
  result=dict(status='failed'if failed else'completed',mode=self.mode,**self.spec,topology=dict(tp=2,pp=2,ep=2,world_size=4),
    rounds=self.rounds,steps=rows,logits=self.calls,errors=errors,logit_bytes=self.logit_bytes,pid=os.getpid(),host=socket.gethostname(),
    scope='actual InputBatch IDs/query positions; owned16layer stage-root forward event includes TP/EP collectives and paging waits; host execute/sample are submissions',
    numeric_copy_hooks=self.mode=='correctness',formal_performance_allowed=False)
  file=self.path/'manifest.json'
  try:save(file,result)
  finally:self.log.close()
  return dict(global_rank=self.rank,tp_rank=self.spec['tp_rank'],pp_rank=self.spec['pp_rank'],manifest=str(file),sha256=sha(file),status=result['status'],hooks_restored=not self.handles and not self.patches.entries)

