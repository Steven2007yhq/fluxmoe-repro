"""Actual scheduler/input bridge and nonblocking Algorithm2 producer/consumer."""
import functools
import inspect
import math
import os
from pathlib import Path
from fluxmoe.tp2pp1.pp1_contract import *
from fluxmoe.tp2pp1.pp1_policy import *
from fluxmoe.paper_signals import Reader

class Profiles:
 def __init__(self,pager,max_pending=128):self.clock_stream=None;self.pager=pager;self.current=None;self.pending=[];self.complete=[];self.limit=max_pending;self.decode_count=0
 def begin(self,step):
  import torch
  require(self.current is None and len(self.pending)<self.limit,'profile backlog/current cap reached')
  if step['pure_decode']:self.decode_count+=1
  self.current=dict(version=self.pager.state.snapshot().version,decode_iteration=self.decode_count,phase='decode'if step['pure_decode']else'prefill',
   B_act=step['B_act'],B_rem=step['B_rem'],scheduler_sequence=step['sequence'],actual_ids=list(step['actual_ids']),input_starts=list(step['input_starts']),input_counts=list(step['input_counts']),scheduler_fingerprint=step['fingerprint'],loads={},resident_layers=sorted(self.pager.residents),failed=False)
  self.current['start']=torch.cuda.Event(enable_timing=True);self.current['start'].record(torch.cuda.current_stream())
 def issue(self,layer):
  import torch
  if self.clock_stream is None:self.clock_stream=torch.cuda.Stream(device=self.pager.device,priority=0)
  event=torch.cuda.Event(enable_timing=True);event.record(self.clock_stream);return event
 def loaded(self,layer,issue,spans):self.current['loads'][layer]=(issue,list(spans))
 def use(self,layer,stream):pass
 def end(self,failed=False):
  import torch
  if self.current is None:return
  self.current['end']=torch.cuda.Event(enable_timing=True);self.current['end'].record(torch.cuda.current_stream());self.current['failed']=failed
  self.pending.append(self.current);self.current=None
 def collect(self):
  ready=[];waiting=[]
  for p in self.pending:
   if not p['end'].query()or any(not issued.query()or any(not e.query()for *_,e in spans)for issued,spans in p['loads'].values()):waiting.append(p);continue
   require(not p['failed'],'failed forward cannot be a controller profile')
   loads={};service={}
   for local,l in enumerate(self.pager.spec['layers']):
    if l in p['resident_layers']:loads[l]=0.;service[l]=0.;continue
    require(local in p['loads'],'pageable layer materialization profile missing');issued,spans=p['loads'][local]
    require(spans and issued.query(),'load issue timestamp incomplete');loads[l]=max(issued.elapsed_time(e)for *_,e in spans)
    service[l]=max(start.elapsed_time(e)for *_,start,e in spans)
   row={k:v for k,v in p.items()if k not in('start','end','loads')};row.update(forward_ms=p['start'].elapsed_time(p['end']),load_layer_ms=loads,backend_service_ms_excluding_WAR=service,profiles_complete=True)
   require(math.isfinite(row['forward_ms'])and row['forward_ms']>0 and all(math.isfinite(v)and v>=0 for v in loads.values()),'invalid completed GPU profile')
   require(len(self.complete)<10000,'completed profile log cap reached')
   ready.append(row);self.complete.append(row)
  self.pending=waiting;return ready

class Manager:
 def __init__(self,pager,CI=16,AG=.25):
  self.suspend_actuation=os.environ.get('FLUXMOE_PAPER_CONTROLLED_TRANSITIONS')=='1';self.pager=pager;self.planner=PaperPlanner(CI,AG,.9);self.profile=Profiles(pager);self.proposed=restore_state(pager.specs,encode_state(pager.state),pager.budget.cpu_cap);self.log=[]
 def boundary(self,step):
  p=self.pager;p.collect_retired();published=p.publish_prepared()
  if published:self.proposed=restore_state(p.specs,encode_state(p.state),p.budget.cpu_cap)
  completed=self.profile.collect()
  for profile in completed:
   if profile['phase']!='decode'or profile['decode_iteration']%self.planner.control_interval:continue
   require(len(self.log)<10000,'controller decision log cap reached')
   reason=None
   if self.suspend_actuation:reason='controlled_lifecycle_numeric_test_actuation_suspended'
   elif not step['pure_decode']or step['B_act']==0:reason='prefill_or_no_active_disabled'
   elif profile['version']!=p.state.snapshot().version:reason='completed_profile_old_backend_version'
   elif profile['B_act']!=step['B_act']:reason='completed_profile_different_batch'
   elif p.prepared:reason='backend_preparation_pending'
   if reason:self.log.append(dict(action='none',reason=reason,profile=profile));continue
   target=self.proposed if self.proposed.resident_layers!=p.residents or p.residents else p.state
   decision=self.planner.observe(target,iteration=profile['decode_iteration'],active_batch=step['B_act'],remaining_batch=step['B_rem'],forward_ms=profile['forward_ms'],load_ms=profile['load_layer_ms'].values(),between_launches=False)
   row=dict(action=decision.action,reason=decision.reason,rho=None if decision.rho is None or not math.isfinite(decision.rho)else decision.rho,rho_infinite=decision.rho==math.inf,
    profile=profile,current_B_act=step['B_act'],current_B_rem=step['B_rem'],requires_relaunch=decision.requires_relaunch,changes={key_text(k):v for k,v in decision.changes.items()})
   if decision.changes:
    if target is self.proposed or decision.requires_relaunch:
     if target is p.state:self.proposed=restore_state(p.specs,encode_state(p.state),p.budget.cpu_cap);target=self.proposed
     d=self.planner.observe(target,iteration=profile['decode_iteration'],active_batch=step['B_act'],remaining_batch=step['B_rem'],forward_ms=profile['forward_ms'],load_ms=profile['load_layer_ms'].values(),between_launches=True)
     self.planner.apply(target,d,between_launches=True);target.publish_iteration();row['effect']='next_launch_only'
    else:
     try:p.prepare_changes(decision);row['effect']='prepared_for_next_iteration'
     except ValueError as e:row['effect']='held_for_peak_budget';row['budget_error']=str(e)
   self.log.append(row)
  self.proposed=restore_state(p.specs,encode_state(p.state),p.budget.cpu_cap)if self.proposed.resident_layers==p.residents and not p.residents and not p.prepared else self.proposed
  return published
 def proposal(self):
  b=self.pager.budget;a=b.account(self.pager.specs,self.proposed.backends)
  maximum=max(0,b.kv+a['GPU_margin_bytes']);maximum=maximum//(16*65536)*(16*65536)
  return dict(state=encode_state(self.proposed),decisions=list(self.log),profiles=list(self.profile.complete),
   next_launch_budget_with_current_KV=a,potential_KV_limit_next_launch_bytes=maximum,
   KV_growth_within_launch_bytes=0,layer_mapping_fixed_this_launch=sorted(self.pager.residents),scope='preceding completed profiles only; layer changes materialize only in a new engine launch; next KV requires cross-rank minimum and actual allocation checks')

class Bridge:
 def __init__(self,worker,manager):
  from fluxmoe.hybrid_capture import PatchStack
  self.worker=worker;self.manager=manager;self.reader=Reader(os.environ['FLUXMOE_PAPER_SIGNAL_DIR']);self.patches=PatchStack();self.current=None;self.signal=None
  runner=worker.model_runner;old=runner.execute_model
  @functools.wraps(old)
  def execute(*args,**kwargs):
   bound=inspect.signature(old).bind(*args,**kwargs);bound.apply_defaults();s=bound.arguments['scheduler_output']
   if bound.arguments.get('dummy_run',False)or s.total_num_scheduled_tokens==0:return old(*args,**kwargs)
   self.signal=self.reader.consume(s)
   try:return old(*args,**kwargs)
   finally:self.current=None;self.signal=None
  self.patches.replace(runner,'execute_model',execute);old_prepare=runner.prepare_inputs
  @functools.wraps(old_prepare)
  def prepare(*args,**kwargs):
   batch=old_prepare(*args,**kwargs)
   if self.signal is not None:
    counts=list(map(int,batch.num_scheduled_tokens));pre=list(map(bool,batch.is_prefilling_np));ids=list(batch.req_ids)
    require(dict(zip(ids,counts))==self.signal['scheduled_counts'],'actual InputBatch/scheduler fingerprint mismatch')
    active=sum(not v for v in pre);require(all(q==1 for q,v in zip(counts,pre)if not v),'speculative decode unsupported')
    self.current=dict(self.signal,B_act=active,pure_decode=bool(pre)and not any(pre),actual_ids=ids,input_starts=list(map(int,batch.num_computed_tokens_np)),input_counts=counts)
   return batch
  self.patches.replace(runner,'prepare_inputs',prepare)
 def close(self):self.patches.close()

from fluxmoe.integrations.tp2ep2 import Controller
class PaperController(Controller):
 def __init__(self,model,mode,report,adapter,pager):
  from fluxmoe.phase_journal import Journal
  self.runtime_journal=Journal(Path(os.environ['FLUXMOE_PHASE_JOURNAL_DIR'])/f'paper-runtime-rank{pager.rank}-pid{os.getpid()}.jsonl',global_rank=pager.rank,phase='runtime_controller')
  pager.journal=self.runtime_journal
  self.manager=Manager(pager);self.bridge=None;self.layer_profile=None;super().__init__(model,mode,report,adapter,pager)
 def before(self,module,args,kwargs):
  real=self.bridge.current if self.bridge else None
  if real:
   with self.runtime_journal.span('completed_profiles_collect_decide_prepare_publish',scheduler_sequence=real['sequence']):self.manager.boundary(real)
   self.manager.profile.begin(real);self.pager.profile=self.manager.profile
  elif self.layer_profile is not None:self.layer_profile.begin();self.pager.profile=self.layer_profile  # 无调度器信号时的逐层计时
  else:self.pager.profile=None
  try:super().before(module,args,kwargs)
  except BaseException:self.manager.profile.end(True);self.pager.profile=None;raise
 def after(self,module,args,kwargs,output):
  try:super().after(module,args,kwargs,output)
  finally:
   if self.layer_profile is not None and self.pager.profile is self.layer_profile:self.layer_profile.end()
   self.manager.profile.end(output is None);self.pager.profile=None
 def status(self,include_trace=False):
  self.manager.profile.collect()
  result=super().status(include_trace);result['paper_policy']=self.manager.proposal();return result
 def close(self):
  if self.bridge is not None:self.bridge.close();self.bridge=None
  try:super().close()
  finally:self.runtime_journal.close()
