"""K1 extended source ABI. Old frozen DLL/handles are never accepted here."""
import ctypes as C
import hashlib
import os
import threading
import time
from pathlib import Path
from .cuda_codec import CudaCompressedTensor,_load_library,_native_call
from .hybrid_contract import require,read,sha

def bind_dynamic():
 path=Path(os.environ.get('FLUXMOE_CUDA_LIBRARY',''));root=Path(__file__).resolve().parent.parent
 require(path.is_file(),'explicit extended K1 library required')
 meta=read(path.with_suffix('.json'))
 for file,field in [('huffman_decode.cu','source_sha256'),('huffman_dynamic.cu','extension_sha256'),('dynamic_resources.hpp','resources_sha256')]:
  require(meta[field]==sha(root/'native'/file),'dynamic source/base/header receipt mismatch')
 require(meta['artifact_sha256']==sha(path)and meta['packed_global_fallback']is True and meta['packed_block_threads']==128,'extended K1 receipt mismatch')
 lib=_load_library();ptr=C.c_void_p;sz=C.c_size_t;pi=C.POINTER(C.c_int)
 signatures=dict(wait=[ptr,sz],poll=[ptr,pi],retire=[ptr,sz,C.POINTER(ptr),pi],destroy=[ptr])
 for name,args in signatures.items():
  f=getattr(lib,'fluxmoe_dynamic_source_'+name);f.argtypes=args+[C.c_char_p,sz];f.restype=C.c_int
 for name,args in [('poll',[ptr,pi,pi]),('destroy',[ptr])]:
  f=getattr(lib,'fluxmoe_dynamic_retirement_'+name);f.argtypes=args+[C.c_char_p,sz];f.restype=C.c_int
 lib.fluxmoe_dynamic_source_create.argtypes=list(lib.fluxmoe_cuda_source_create.argtypes[:-4])+[sz,C.POINTER(ptr),C.POINTER(sz),C.c_char_p,sz]
 lib.fluxmoe_dynamic_source_create.restype=C.c_int
 return lib

class Retirement:
 def __init__(self,lib,handle,bytes):self.lib=lib;self.handle=handle;self.bytes=bytes;self.closed=False
 def poll(self):
  if self.closed:return True
  ready,failed=C.c_int(),C.c_int();_native_call(self.lib.fluxmoe_dynamic_retirement_poll,self.handle,C.byref(ready),C.byref(failed))
  if ready.value:self.closed=True;self.handle=C.c_void_p();require(failed.value==0,'retired source had sticky CUDA decoder errors')
  return self.closed
 def close(self):
  if not self.closed:_native_call(self.lib.fluxmoe_dynamic_retirement_destroy,self.handle);self.closed=True;self.handle=C.c_void_p()

class DynamicSource(CudaCompressedTensor):
 def __init__(self,encoded,device,management_stream,async_create=False,phase_recorder=None,phase_tags=None):
  lib=bind_dynamic();self.management_stream=management_stream
  if not async_create:
   super().__init__(encoded,device,256,'native','packed',phase_recorder,phase_tags);return
  from .fast_codec import prepare
  from contextlib import nullcontext
  def span(name):return phase_recorder.span(name,**(phase_tags or{}))if phase_recorder else nullcontext()
  started=time.perf_counter()
  with span('restore_native_CPU_validation_index'):p=prepare(encoded,256)
  cpu_prepare_seconds=time.perf_counter()-started
  self._lock=threading.RLock();self._handle=C.c_void_p();self._closed=False;self._library=lib;self.device=device;self.decoder='packed';self.chunk_size=256
  self.count=p['count'];self.output_bytes=self.count*2;self.container_bytes=len(encoded);self.container_sha256=hashlib.sha256(encoded).hexdigest()
  self.decode_submissions=0;self.preparation_backend='native';self.initialization_profile=dict(native_CPU_validation_index_seconds=cpu_prepare_seconds);self.device_bytes=0
  sm=(C.c_uint8*self.count).from_buffer_copy(p['sign_mantissa']);bits=(C.c_uint8*len(p['stream'])).from_buffer_copy(p['stream'])
  offsets=(C.c_uint64*len(p['offsets']))(*p['offsets']);nodes=len(p['symbols']);arrays=[(C.c_int32*nodes)(*p[k])for k in('left','right','symbols')];allocated=C.c_size_t()
  enqueue_started=time.perf_counter()
  with span('restore_native_allocate_pinned_stage_and_async_H2D_enqueue'):
   _native_call(lib.fluxmoe_dynamic_source_create,device,sm,bits,self.count,p['bit_count'],offsets,len(offsets)-1,256,*arrays,nodes,
    management_stream.cuda_stream,C.byref(self._handle),C.byref(allocated))
  self.initialization_profile['allocate_stage_H2D_enqueue_host_seconds']=time.perf_counter()-enqueue_started
  self.initialization_profile['GPU_upload_completion_scope']='native readiness event queried before publication; enqueue wall is not GPU transfer time'
  self.device_bytes=allocated.value;self.preparation_ms=(time.perf_counter()-started)*1000
 def ready(self):
  value=C.c_int();_native_call(self._library.fluxmoe_dynamic_source_poll,self._handle,C.byref(value));return bool(value.value)
 def decode_into(self,destination,stream,output_bytes=None):
  _native_call(self._library.fluxmoe_dynamic_source_wait,self._handle,stream)
  return super().decode_into(destination,stream,output_bytes)
 def retire(self):
  ticket=C.c_void_p();submitted=C.c_int()
  _native_call(self._library.fluxmoe_dynamic_source_retire,self._handle,self.management_stream.cuda_stream,C.byref(ticket),C.byref(submitted))
  if not submitted.value:return None
  self._closed=True;self._handle=C.c_void_p();return Retirement(self._library,ticket,self.device_bytes)
 def close(self):
  if not getattr(self,'_closed',True):
   _native_call(self._library.fluxmoe_dynamic_source_destroy,self._handle);self._handle=C.c_void_p();self._closed=True
