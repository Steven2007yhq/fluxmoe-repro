"""Host stage timing. GPU completion is always explicit in each record's scope."""
import contextlib
import json
import os
from pathlib import Path
import platform
import time
import uuid

class Journal:
 def __init__(self,path,**identity):
  self.path=Path(path);self.file=self.path.open('x');self.identity=dict(host=platform.node(),pid=os.getpid(),**identity);self.stack=[]
 def emit(self,event,**data):
  row=dict(schema=1,event=event,unix_ns=time.time_ns(),monotonic_ns=time.perf_counter_ns(),**self.identity,**data)
  self.file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');self.file.flush()
 @contextlib.contextmanager
 def span(self,stage,scope='host_wall_no_implicit_GPU_fence',**tags):
  span=uuid.uuid4().hex;parent=self.stack[-1]if self.stack else None;self.stack.append(span)
  self.emit('begin',span=span,parent=parent,stage=stage,scope=scope,**tags)
  start=time.perf_counter_ns()
  try:yield
  except BaseException as e:
   self.emit('end',span=span,parent=parent,stage=stage,scope=scope,status='failed',error=repr(e),duration_ns=time.perf_counter_ns()-start,**tags);raise
  else:self.emit('end',span=span,parent=parent,stage=stage,scope=scope,status='completed',duration_ns=time.perf_counter_ns()-start,**tags)
  finally:
   assert self.stack.pop()==span
 def close(self):self.file.close()

def cpu_memory():
 result={}
 for line in Path('/proc/self/status').read_text().splitlines():
  key,_,value=line.partition(':')
  if key in ('VmRSS','VmHWM','VmPin','VmLck'):result[key+'_bytes']=int(value.split()[0])*1024
 return result

def audit_journal(path):
 open_spans={};count=0
 for line in Path(path).read_text().splitlines():
  row=json.loads(line)
  if row['event']=='begin':
   if row['span']in open_spans:raise ValueError('duplicate begin')
   open_spans[row['span']]=row
  elif row['event']=='end':
   begin=open_spans.pop(row['span'])
   if row['duration_ns']<0 or row['monotonic_ns']<begin['monotonic_ns']:raise ValueError('negative/reversed time')
   if row['stage']!=begin['stage'] or row['parent']!=begin['parent']:raise ValueError('span identity changed')
   count+=1
 if open_spans:raise ValueError('unfinished spans; preserve as incomplete, never success')
 return dict(status='passed',completed_spans=count,additive_total_not_defined='nested/parallel spans must not be summed as elapsed wall')

