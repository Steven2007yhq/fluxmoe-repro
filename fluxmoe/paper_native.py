"""Explicit new native artifacts. Never builds or loads a CUDA DLL on import."""
import os
from pathlib import Path
from .hybrid_contract import *

def verify_libraries():
 root=Path(__file__).resolve().parent.parent
 paths=dict(cpu=root/'native/build/libfluxmoe_cpu_codec.so',k1=Path(os.environ.get('FLUXMOE_CUDA_LIBRARY','')),vmm=Path(os.environ.get('FLUXMOE_MIXED_VMM_LIBRARY','')))
 files=dict(cpu={'source_sha256':'cpu_codec.cpp'},k1={'source_sha256':'huffman_decode.cu','extension_sha256':'huffman_dynamic.cu','resources_sha256':'dynamic_resources.hpp'},vmm={'source_sha256':'mixed_paged_arena.cpp','geometry_sha256':'mixed_geometry.hpp'})
 out={}
 for kind,path in paths.items():
  require(path.is_file(),'explicit new native artifact missing: '+kind);meta=read(path.with_suffix('.json'));field='library_sha256'if kind=='vmm'else'artifact_sha256'
  require(meta[field]==sha(path),'native artifact receipt mismatch: '+kind)
  for key,name in files[kind].items():require(meta[key]==sha(root/'native'/name),'native source receipt mismatch: '+name)
  out[kind]=dict(path=str(path.resolve()),sha256=sha(path),metadata=meta)
 require(out['k1']['metadata']['packed_global_fallback']is True and out['k1']['metadata']['packed_block_threads']==128,'K1 CTA128 global fallback required')
 return out
