"""Shared-account observation for one supervisor-owned four-GPU job."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import _thread
from .hybrid_contract import require

class FourGPUGuard:
 def __init__(self,log,lock=None,max_seconds=2700):
  self.log=Path(log);self.lock=Path(lock)if lock else Path.home()/'fluxmoe-runs/fluxmoe-authorized-GPU.lock'
  ids=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');require(len(ids)==4 and all(i.strip()for i in ids)and len(set(ids))==4,'select exactly four distinct physical GPU IDs/UUIDs explicitly')
  require(len({i.strip()for i in ids})==4,'GPU IDs must remain distinct after whitespace normalization')
  self.ids=','.join(i.strip()for i in ids);self.sid=os.getsid(0);require(self.sid==os.getpgrp()==os.getpid(),'dedicated supervisor-owned process group/session required')
  self.fd=None;self.file=None;self.thread=None;self.event=threading.Event();self.failure=None;self.started=None;self.cap=max_seconds;self.topology=None
 def topology_snapshot(self):
  p=subprocess.run(['nvidia-smi','topo','-m'],capture_output=True,text=True,timeout=8)
  require(p.returncode==0,'target topology snapshot failed: '+p.stderr);return p.stdout
 def snapshot(self):
  def query(kind,fields):
   p=subprocess.run(['nvidia-smi','-i',self.ids,'--query-'+kind+'='+fields,'--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=8)
   require(p.returncode==0,'selected GPU query failed: '+p.stderr);return p.stdout
  gpu=query('gpu','index,uuid,name,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory,pstate')
  apps=query('compute-apps','gpu_uuid,pid,process_name,used_gpu_memory');processes=[];foreign=[]
  for line in apps.splitlines():
   fields=[x.strip()for x in line.split(',')];pid=int(fields[1])
   try:
    p=Path('/proc')/str(pid);stat=(p/'stat').read_text();parts=stat[stat.rfind(')')+2:].split();pgid,sid=int(parts[2]),int(parts[3]);cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
   except(FileNotFoundError,ProcessLookupError):continue
   memory={}
   try:
    for entry in(p/'status').read_text().splitlines():
     key,_,value=entry.partition(':')
     if key in('VmRSS','VmHWM','VmPin','VmLck'):memory[key+'_bytes']=int(value.split()[0])*1024
   except(FileNotFoundError,ProcessLookupError):continue
   row=dict(pid=pid,pgid=pgid,sid=sid,start_ticks=int(parts[19]),command=cmd,gpu_csv=line,CPU_memory=memory);processes.append(row)
   if pgid!=self.sid or sid!=self.sid:foreign.append(row)
  host={}
  for line in Path('/proc/meminfo').read_text().splitlines():
   key,_,value=line.partition(':')
   if key in('MemTotal','MemAvailable','Mlocked','SwapFree'):host[key+'_bytes']=int(value.split()[0])*1024
  return dict(unix_ns=time.time_ns(),monotonic_ns=time.perf_counter_ns(),gpu_csv=gpu,apps_csv=apps,processes=processes,foreign=foreign,host_memory=host,topology=self.topology)
 def poll(self):
  try:
   row=self.snapshot();self.file.write(json.dumps(row)+'\n');self.file.flush()
   if row['foreign']:self.failure='unrelated task on selected GPUs; stop only this owned engine'
  except BaseException as exc:self.failure=repr(exc)
 def start(self):
  self.lock.parent.mkdir(parents=True,exist_ok=True);self.fd=self.lock.open('a')
  try:
   fcntl.flock(self.fd.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);self.file=self.log.open('x');self.started=time.monotonic();self.topology=self.topology_snapshot();self.poll();self.check()
   # CPU expert backups + pinned offload + raw/encoded temporary buffers.
   initial=self.snapshot()
   if 'host_memory'in initial:require(initial['host_memory']['MemAvailable_bytes']>=128*2**30,'at least128GiB current available host RAM required; no capacity reservation assumed')
   def monitor():
    while not self.event.wait(1):
     self.poll()
     if self.started is not None and time.monotonic()-self.started>self.cap:self.failure='owned job resource watchdog wall cap exceeded'
     if self.failure:
      # Interrupt this Python main only. Its finally + owned supervisor handle
      # worker cleanup. Never send a signal to unrelated/shared processes.
      _thread.interrupt_main();return
   self.thread=threading.Thread(target=monitor,daemon=True);self.thread.start()
  except BaseException:self.stop();raise
 def check(self):
  if self.failure:raise RuntimeError(self.failure)
  if self.started is not None and time.monotonic()-self.started>self.cap:raise TimeoutError('owned job resource watchdog wall cap exceeded')
 def stop(self):
  self.event.set()
  if self.thread is not None:
   self.thread.join(timeout=20)
   require(not self.thread.is_alive(),'resource watcher did not stop; retain lock until process exit')
  if self.file is not None and not self.file.closed:self.file.close()
  if self.fd is not None and not self.fd.closed:self.fd.close()

