"""Four-rank engine pager with dependency events only in the hot path.

The immutable legacy pager remains unchanged. Its initialization/native/VMM
preparation is reused. Root Figure6 events are collected independently.
"""
from .cuda_pager import CudaMoEPager,PagingProtocolError
from .planner import TensorKey

class HybridCudaMoEPager(CudaMoEPager):
 def __init__(self,*args,**kwargs):
  import os
  if kwargs.get('max_trace_events',0)!=0 or os.environ.get('FLUXMOE_MATERIALIZATION_TRACE')=='1':
   raise ValueError('hybrid engine uses dependency-only pager; materialization timing is a separate diagnostic')
  kwargs['max_trace_events']=0
  super().__init__(*args,**kwargs)
 def memory(self):
  row=super().memory();row.update(hot_path_timing_events_enabled=False,trace_recording_enabled=False,
    event_scope='load-ready and last-read disable-timing CUDA events preserve RAW/WAR; initialization anchor excluded from timing')
  return row
 def _enqueue_prefetch(self,layer):
  slot=layer%2;self._slot_owner[slot]=layer;ready=[];torch=self._torch
  with torch.cuda.device(self.device):
   for projection in('gate_up','down'):
    for backend in('compressed','cpu'):
     keys=[TensorKey(layer,e,projection)for e in range(self.experts)if(TensorKey(layer,e,projection)in self.cpu_keys)==(backend=='cpu')]
     if not keys:continue
     stream=self._streams[projection,backend];previous=self._last_read[slot]
     if previous is not None:stream.wait_event(previous);self._counters['war_waits']+=1
     done=torch.cuda.Event(enable_timing=False)
     with torch.cuda.stream(stream):
      for key in keys:
       destination=self._views[projection][layer][key.expert]
       if backend=='cpu':destination.copy_(self._host[key],non_blocking=True);self._counters['h2d_copies']+=1
       else:
        self._sources[key].decode_into(destination.data_ptr(),stream.cuda_stream,self._raw_sizes[projection]);self._counters['decode_launches']+=1
      done.record(stream)
     ready.append(done)
  self._ready[layer]=ready
 def acquire(self,layer,compute_stream=None):
  self._open();self._layer(layer)
  if not self._active or self._acquired is not None or layer!=self._next_layer:raise PagingProtocolError('sequential acquire/previous release required')
  stream=self._stream(compute_stream);self._consumer_streams[int(stream.cuda_stream)]=stream
  if layer not in self._ready:self.prefetch(layer)
  for event in self._ready[layer]:stream.wait_event(event);self._counters['raw_waits']+=1
  self._acquired=(layer,stream,None)
  return self.layer_tensors(layer)
 def release(self,layer,compute_stream=None):
  self._open();stream=self._stream(compute_stream)
  if self._acquired is None or self._acquired[0]!=layer or self._acquired[1].cuda_stream!=stream.cuda_stream:raise PagingProtocolError('release must match acquired layer/stream')
  done=self._torch.cuda.Event(enable_timing=False);done.record(stream)
  self._last_read[layer%2]=done;self._slot_owner[layer%2]=None;self._acquired=None;self._next_layer+=1
  if self.prefetch_enabled and layer+2<self.layers:self.prefetch(layer+2)
