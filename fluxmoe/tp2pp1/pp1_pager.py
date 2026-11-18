"""Mixed dedicated VMM + double-buffer paging, versioned runtime backends.

Healthy publication/reclamation uses queries and stream dependencies only.
Explicit synchronize/close are validation/teardown operations, never controls.
"""
import hashlib
import time
from pathlib import Path
from fluxmoe.hybrid_pager import HybridCudaMoEPager
from fluxmoe.tp2pp1.pp1_contract import *
from fluxmoe.tp2pp1.pp1_policy import *
from fluxmoe.paper_vmm import MixedArena
from fluxmoe.paper_sources import DynamicSource

class MixedPager(HybridCudaMoEPager):
 def __init__(self,w13,w2,rank,manifest,plan,budget,journal=None):
  import torch
  self._torch=torch;self.rank=rank;self.spec=rank_spec(rank);self.layers=32;self.experts=4;self.device=torch.cuda.current_device()
  self.specs=specs_from_manifest(manifest,rank);self.state=restore_state(self.specs,plan,budget.cpu_cap);self.budget=budget
  self.residents=frozenset(self.state.resident_layers);self._snapshot=self.state.snapshot();self._backups=(w13,w2);self.journal=journal
  require(len(w13)==len(w2)==32,'owned32layers required');self._closed=False;self._closing=False;self._failed=False;self._active=False
  self._iteration=0;self._next_layer=0;self._acquired=None;self._ready={};self._slot_owner=[None,None];self._last_read=[None,None]
  self._arenas={};self._views={};self._sources={};self._host={};self._streams={};self._consumer_streams={};self._records=[];self.max_trace_events=0
  self._materialization_diagnostic=False;self.prefetch_enabled=True;self._raw_sizes={p:RAW[p]for p in RAW};self._entries={}
  self._counters=dict(decode_launches=0,h2d_copies=0,raw_waits=0,war_waits=0,iterations=0,trace_events_dropped=0)
  self.management=torch.cuda.Stream(device=self.device,priority=0);self.retired=[];self.tickets=[];self.retired_host=[];self.prepared={};self._last_host_read={}
  self.readers=[];self.pending_decision=None;self.upload_staging_cap=512*2**20;self.profile=None;self.history=[];self.initialization_phases={};self.started=time.perf_counter()
  for r in manifest['tensors']:
   if r['global_rank']==rank:self._entries[TensorKey(r['global_layer'],r['local_expert'],r['projection'])]=r
  require(budget.account(self.specs,self.state.backends)['fits'],'initial rank budget exceeded')
  try:
   with self.span('mixed_VMM_dedicated_and_two_shared_blocks'):
    local_res=[self.spec['layers'].index(l)for l in self.residents]
    for p,weights in [('gate_up',w13),('down',w2)]:
     require(all(tuple(t.shape)==((4,28672,4096)if p=='gate_up'else(4,4096,14336))and t.device.type=='cpu'and t.dtype==torch.bfloat16 for t in weights),'raw CPU expert shape/device mismatch')
     arena=MixedArena(32,weights[0].numel()*2,self.device,local_res);self._arenas[p]=arena
     self._views[p]=[arena.tensor(l,tuple(weights[l].shape),torch.bfloat16)for l in range(32)]
     for b in('compressed','cpu'):self._streams[p,b]=torch.cuda.Stream(device=self.device,priority=0)
    require(sum(a.aligned_bytes for a in self._arenas.values())==budget.raw_layer,'actual VMM alignment exceeds planned layer bytes; reject and replan')
   for local,global_l in enumerate(self.spec['layers']):
    for p,weights in [('gate_up',w13),('down',w2)]:
     if global_l in self.residents:
      with self.span('resident_initial_H2D',global_layer=global_l,projection=p):self._views[p][local].copy_(weights[local])
     for e in range(4):
      key=TensorKey(global_l,e,p);raw=weights[local][e].view(torch.uint8).numpy().tobytes()
      require(hashlib.sha256(raw).hexdigest()==self._entries[key]['raw_sha256'],'cache/checkpoint expert bytes differ')
      del raw
      backend=self._snapshot.backends[key]
      if backend=='compressed':
       with self.span('cached_native_source_prepare_upload',global_layer=global_l,expert=e,projection=p):self._sources[key]=self.new_source(key,False)
      elif backend=='cpu':
       with self.span('initial_CPU_clone_pin',global_layer=global_l,expert=e,projection=p):self._host[key]=weights[local][e].clone().pin_memory()
   with self.span('mixed_initialization_completion'):torch.cuda.synchronize(self.device)
   self.setup_seconds=time.perf_counter()-self.started
  except BaseException:
   try:self.close()
   except BaseException:pass
   raise
 def span(self,name,**tags):
  from contextlib import nullcontext
  return self.journal.span(name,**tags)if self.journal else nullcontext()
 def encoded(self,key):
  row=self._entries[key];path=Path(row['filename']);require(path.is_file()and sha(path)==row['container_sha256'],'cached source missing/changed')
  return path.read_bytes()
 def new_source(self,key,async_create):
  source=DynamicSource(self.encoded(key),self.device,self.management,async_create,self.journal,dict(global_layer=key.layer,expert=key.expert,projection=key.projection))
  if self.journal:self.journal.emit('native_source_preparation',global_layer=key.layer,expert=key.expert,projection=key.projection,async_restore=async_create,profile=source.initialization_profile,device_bytes=source.device_bytes)
  require(source.device_bytes==self.specs[key].compressed_bytes,'exact native source byte accounting differs')
  return source
 def gkey(self,local,e,p):return TensorKey(self.spec['layers'][local],e,p)
 def begin_iteration(self):
  require(not self.state.metadata.has_pending,'unpublished backend state')
  self.collect_retired();self._snapshot=self.state.snapshot()
  require(len(self.history)<20000,'paper runtime history cap reached')
  self.history.append(dict(event='iteration_begin',iteration=self._iteration+1,version=self._snapshot.version,resident_layers=sorted(self.residents),budget=self.live_budget()))
  super().begin_iteration()
 def prefetch(self,layer):
  if self.spec['layers'][layer]in self.residents:
   self._ready[layer]=[];return
  return super().prefetch(layer)
 def _enqueue_prefetch(self,layer):
  slot=layer%2;self._slot_owner[slot]=layer;ready=[];torch=self._torch
  load_spans=[];issue=self.profile.issue(layer)if self.profile else None
  for p in RAW:
   for b in('compressed','cpu'):
    keys=[self.gkey(layer,e,p)for e in range(4)if self._snapshot.backends[self.gkey(layer,e,p)]==b]
    if not keys:continue
    stream=self._streams[p,b]
    old=self._last_read[slot]
    if old is not None:stream.wait_event(old);self._counters['war_waits']+=1
    done=torch.cuda.Event(enable_timing=self.profile is not None)
    with torch.cuda.stream(stream):
     start=None
     if self.profile:
      start=torch.cuda.Event(enable_timing=True);start.record(stream)
     for key in keys:
      token=self.state.metadata.begin_read(self._snapshot,key)
      self.readers.append((token,done))
      target=self._views[p][layer][key.expert]
      if b=='cpu':target.copy_(self._host[key],non_blocking=True);self._counters['h2d_copies']+=1
      else:self._sources[key].decode_into(target.data_ptr(),stream.cuda_stream,RAW[p]);self._counters['decode_launches']+=1
     done.record(stream)
    ready.append(done)
    if start is not None:load_spans.append((p,b,start,done))
    for key in keys:
     if b=='cpu':self._last_host_read.setdefault(key,[]).append(done)
  self._ready[layer]=ready
  if self.profile:self.profile.loaded(layer,issue,load_spans)
 def acquire(self,layer,compute_stream=None):
  if self.profile:self.profile.use(layer,self._stream(compute_stream))  # 计算流到达本层、等待加载之前的时刻
  return super().acquire(layer,compute_stream)
 def release(self,layer,compute_stream=None):
  if self.spec['layers'][layer]not in self.residents:return super().release(layer,compute_stream)
  stream=self._stream(compute_stream)
  require(self._acquired is not None and self._acquired[0]==layer and self._acquired[1].cuda_stream==stream.cuda_stream,'resident release mismatch')
  self._acquired=None;self._next_layer+=1
  if layer+2<self.layers:self.prefetch(layer+2)
 def prepare_changes(self,decision):
  changes=decision.changes
  require(decision.source_version==self.state.snapshot().version and not decision.requires_relaunch,'stale or resident-changing runtime decision')
  require(not self._active and not self.prepared,'only one pending change set at iteration boundary')
  require(all(self.state.backends[k]in('cpu','compressed')and v in('cpu','compressed')for k,v in changes.items()),'resident mappings change only between launches')
  extra=sum(self.specs[k].compressed_bytes for k,v in changes.items()if v=='compressed')
  cpu_extra=sum(self.specs[k].raw_bytes for k,v in changes.items()if v=='cpu')
  require(extra<=self.upload_staging_cap,'bounded async source upload staging cap exceeded')
  require(self.live_budget(extra,cpu_extra)['fits'],'prepare peak including retired copies exceeds GPU/CPU budget')
  try:
   for key,backend in changes.items():
    if backend=='cpu':
     local=self.spec['layers'].index(key.layer);weights=self._backups[0 if key.projection=='gate_up'else 1]
     with self.span('dynamic_CPU_clone_pin',global_layer=key.layer,expert=key.expert,projection=key.projection):value=weights[local][key.expert].clone().pin_memory()
    else:
     with self.span('dynamic_compressed_source_async_restore',global_layer=key.layer,expert=key.expert,projection=key.projection):value=self.new_source(key,True)
    self.prepared[key]=(backend,value)
   cpu_peak=sum(v.numel()*2 for v in self._host.values())+sum(v.numel()*2 for v,_ in self.retired_host)+sum(v.numel()*2 for b,v in self.prepared.values()if b=='cpu')
   require(cpu_peak<=self.budget.cpu_cap,'pinned expert preparation peak exceeds CPU cap')
   self.pending_decision=decision
  except BaseException:
   for b,v in self.prepared.values():
    if b=='compressed':v.close()
   self.prepared.clear();raise
 def publish_prepared(self):
  if not self.prepared:return False
  if any(b=='compressed'and not v.ready()for b,v in self.prepared.values()):return False
  changes={k:b for k,(b,v)in self.prepared.items()};before=self.state.snapshot().version
  PaperPlanner().apply(self.state,self.pending_decision);self.state.publish_iteration();self.pending_decision=None
  for k,(b,v)in self.prepared.items():
   if b=='cpu':self._host[k]=v;self.retired.append(self._sources.pop(k))
   else:
    self._sources[k]=v;self.retired_host.append((self._host.pop(k),self._last_host_read.pop(k,[])))
  self.prepared.clear();self.history.append(dict(event='publish',iteration=self._iteration+1,old_version=before,new_version=self.state.snapshot().version,changes={key_text(k):v for k,v in changes.items()},budget=self.live_budget()))
  return True
 def collect_retired(self):
  pending=[]
  for token,event in self.readers:
   if event.query():self.state.metadata.complete_read(token)
   else:pending.append((token,event))
  self.readers=pending
  self.state.metadata.drain_reclaimable() # Real storage remains in native/host retirement ledgers.
  keep=[]
  for source in self.retired:
   ticket=source.retire()
   if ticket is None:keep.append(source)
   else:self.tickets.append(ticket)
  self.retired=keep;self.tickets=[t for t in self.tickets if not t.poll()]
  self.retired_host=[(v,events)for v,events in self.retired_host if not all(e.query()for e in events)]
  for k,events in self._last_host_read.items():self._last_host_read[k]=[e for e in events if not e.query()]
 def live_budget(self,extra=0,cpu_extra=0):
  pending=extra+sum(s.device_bytes for s in self.retired)+sum(t.bytes for t in self.tickets)+sum(v.device_bytes for b,v in self.prepared.values()if b=='compressed')
  cpu_pending=cpu_extra+sum(v.numel()*2 for v,_ in self.retired_host)+sum(v.numel()*2 for b,v in self.prepared.values()if b=='cpu')
  return self.budget.account(self.specs,self.state.backends,pending,cpu_pending)
 def memory(self):
  return dict(preparation_backend='native',decoder='packed',setup_seconds=getattr(self,'setup_seconds',0),stream_priorities={str(k):s.priority for k,s in self._streams.items()},
   vmm_physical_bytes=sum(a.physical_bytes for a in self._arenas.values()),compressed_device_source_bytes=sum(s.device_bytes for s in self._sources.values()),
   pinned_host_expert_bytes=sum(v.numel()*2 for v in self._host.values()),host_expert_budget_bytes=self.budget.cpu_cap,
   resident_global_layers=sorted(self.residents),metadata=encode_state(self.state),budget=self.live_budget(),retired_sources=len(self.retired),retirement_tickets=len(self.tickets),retired_host_copies=len(self.retired_host),pending_changes=len(self.prepared),
   materialization_diagnostic=False,hot_path_timing_events_enabled=True,intrinsic_controller_timing_events_enabled=True,trace_recording_enabled=False,
   timing_scope='intrinsic paper controller events, not external profiler',paper_runtime_history=list(self.history))
 def synchronize(self):
  for s in [*self._streams.values(),*self._consumer_streams.values(),self.management]:s.synchronize()
  for s in [*self._sources.values(),*self.retired]:s.check()
  self.collect_retired() # May enqueue stream-ordered frees after the first fence.
  self.management.synchronize();self.collect_retired()
  require(not self.retired and not self.tickets,'retirement did not complete after explicit validation fence')
 def close(self):
  if self._closed:return
  errors=[]
  try:self.synchronize()
  except BaseException as e:errors.append(repr(e))
  for t in self.tickets:
   try:t.close()
   except BaseException as e:errors.append(repr(e))
  self.tickets=[]
  for s in [*self._sources.values(),*self.retired]:
   try:s.close()
   except BaseException as e:errors.append(repr(e))
  self.retired=[]
  for b,v in self.prepared.values():
   if b=='compressed':
    try:v.close()
    except BaseException as e:errors.append(repr(e))
  self._sources.clear();self.prepared.clear();self._views.clear();self._host.clear();self.retired_host.clear();self._backups=([],[])
  for a in self._arenas.values():
   try:a.close()
   except BaseException as e:errors.append(repr(e))
  self._closed=not errors
  require(not errors,'mixed pager close failure: '+str(errors))
