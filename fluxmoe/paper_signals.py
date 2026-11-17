"""Authoritative scheduler B_rem, transported without modifying vLLM dataclasses.

Per-job append log: scheduler writes before dispatch; each worker verifies the
next exact SchedulerOutput fingerprint. No request-ID suffix/call-position guess.
This transport overhead is explicit and included in runtime wall measurements.
"""
import functools
import hashlib
import json
import os
from pathlib import Path
import time
from .hybrid_contract import require

def fingerprint(output):
 c=output.scheduled_cached_reqs
 row=dict(counts=dict(output.num_scheduled_tokens),finished=sorted(output.finished_req_ids),
  preempted=sorted(output.preempted_req_ids),resumed=sorted(c.resumed_req_ids),cached_ids=list(c.req_ids),
  computed=list(c.num_computed_tokens),output_counts=list(c.num_output_tokens),new=[r.req_id for r in output.scheduled_new_reqs])
 return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def wrap_scheduler(cls):
 original=cls.schedule
 @functools.wraps(original)
 def schedule(self,*args,**kwargs):
  out=original(self,*args,**kwargs)
  if not out.total_num_scheduled_tokens:return out
  running,waiting=self.get_request_counts();remaining=running+waiting
  require(remaining>=len(out.num_scheduled_tokens)>0,'actual scheduler remaining coverage invalid')
  n=getattr(self,'_paper_signal_sequence',0);require(n<10000,'scheduler signal cap reached; never silently truncate')
  row=dict(sequence=n,pid=os.getpid(),fingerprint=fingerprint(out),B_rem=remaining,running=running,waiting=waiting,
   scheduled_requests=len(out.num_scheduled_tokens),scheduled_counts=dict(out.num_scheduled_tokens),
   observed_finished=sorted(out.finished_req_ids),unix_ns=time.time_ns(),source='Scheduler.get_request_counts: running+waiting+skipped_waiting')
  path=Path(os.environ['FLUXMOE_PAPER_SIGNAL_DIR']);path.mkdir(parents=True,exist_ok=True)
  with(path/'scheduler.jsonl').open('a')as f:f.write(json.dumps(row)+'\n');f.flush()
  self._paper_signal_sequence=n+1
  return out
 cls.schedule=schedule

class Reader:
 def __init__(self,path):self.path=Path(path)/'scheduler.jsonl';self.offset=0;self.next=0
 def consume(self,output):
  require(self.path.is_file(),'authoritative scheduler signal absent; no B_rem approximation fallback')
  with self.path.open()as f:f.seek(self.offset);line=f.readline();self.offset=f.tell()
  require(line.endswith('\n'),'scheduler dispatch outran durable complete signal')
  row=json.loads(line);require(row['sequence']==self.next and row['fingerprint']==fingerprint(output),'scheduler/worker exact output fingerprint or sequence mismatch')
  self.next+=1;return row

_installed=False
def ensure_install():
 if not _installed:install()

def install():
 global _installed
 if _installed:return

 import importlib.abc,importlib.machinery,sys
 target='vllm.v1.core.sched.scheduler'
 require(target not in sys.modules,'scheduler imported before per-job paper hook')
 class Finder(importlib.abc.MetaPathFinder):
  def find_spec(self,name,path=None,target_module=None):
   if name!=target:return None
   spec=importlib.machinery.PathFinder.find_spec(name,path);require(spec is not None,'pinned scheduler source missing');loader=spec.loader
   class Loader(importlib.abc.Loader):
    def create_module(self,s):return loader.create_module(s)if hasattr(loader,'create_module')else None
    def exec_module(self,module):loader.exec_module(module);wrap_scheduler(module.Scheduler)
   spec.loader=Loader();return spec
 sys.meta_path.insert(0,Finder());_installed=True
