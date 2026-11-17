"""Immutable per-launch mixed VMM. No implicit build and no CUDA on import."""
import ctypes
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from .cuda_vmm import CudaPagedArena,_call
from .hybrid_contract import require,read,sha

class MixedArena(CudaPagedArena):
 def __init__(self,layers,layer_bytes,device=0,resident_layers=()):
  require(type(layers)is int and layers>0 and type(layer_bytes)is int and layer_bytes>0,'positive VMM geometry required')
  resident=set(resident_layers);require(resident<=set(range(layers)),'unknown resident local layer')
  path=Path(os.environ.get('FLUXMOE_MIXED_VMM_LIBRARY',''))
  require(path.is_file(),'explicit mixed VMM library required; never reuse old two-block ABI or auto-build')
  m=read(path.with_suffix('.json'));root=Path(__file__).resolve().parent.parent
  require(m['source_sha256']==sha(root/'native/mixed_paged_arena.cpp')and m['geometry_sha256']==sha(root/'native/mixed_geometry.hpp')and m['library_sha256']==sha(path),'mixed VMM source/artifact mismatch')
  lib=ctypes.CDLL(str(path));ptr=ctypes.c_void_p;size=ctypes.c_size_t
  args=dict(create=[size,size,ctypes.c_int,ctypes.POINTER(ctypes.c_uint8),ctypes.POINTER(ptr)],
   info=[ptr,ctypes.POINTER(ctypes.c_uint64),size,ctypes.POINTER(size),ctypes.POINTER(size),ctypes.POINTER(size)],
   write=[ptr,size,ptr,size],read=[ptr,size,ptr,size],destroy=[ptr])
  proxy={}
  for name,sig in args.items():
   f=getattr(lib,'fluxmoe_mixed_vmm_'+name);f.argtypes=sig+[ctypes.c_char_p,size];f.restype=ctypes.c_int;proxy['fluxmoe_vmm_'+name]=f
  self._native=lib;self._library=SimpleNamespace(**proxy);self.layers=layers;self.layer_bytes=layer_bytes;self.device=device
  self.resident_layers=frozenset(resident);self._lock=threading.RLock();self._live_tensor_leases=0;self._handle=ptr()
  mask=(ctypes.c_uint8*layers)(*[int(i in resident)for i in range(layers)])
  _call(self._library.fluxmoe_vmm_create,layers,layer_bytes,device,mask,ctypes.byref(self._handle))
  try:
   addresses=(ctypes.c_uint64*layers)();physical,logical,g=size(),size(),size()
   _call(self._library.fluxmoe_vmm_info,self._handle,addresses,layers,ctypes.byref(physical),ctypes.byref(logical),ctypes.byref(g))
   self.addresses=tuple(addresses);self.physical_bytes=physical.value;self.logical_bytes=logical.value;self.granularity=g.value
   self.aligned_bytes=(layer_bytes+g.value-1)//g.value*g.value
   require(self.physical_bytes==(len(resident)+2)*self.aligned_bytes,'dedicated plus two-block count differs')
   require(self.addresses==tuple(self.addresses[0]+i*self.aligned_bytes for i in range(layers)),'non-contiguous stable VA')
  except BaseException:self.close();raise
