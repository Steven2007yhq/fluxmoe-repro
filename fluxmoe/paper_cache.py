"""Full512-source metadata and optional OFFLINE CPU preparation; no GPU/network."""
import hashlib
import json
from pathlib import Path
import struct
import time
from .hybrid_contract import *
from .paper_policy import RAW,native_bytes
from .ep2_oracle import RawOracle

def entry(rank,layer,e,projection,container_bytes,raw_sha,container_sha,filename,exact,nodes=512):
 raw=RAW[projection]
 return dict(global_rank=rank,global_layer=layer,local_expert=e,global_expert=rank%2*4+e,projection=projection,
  raw_bytes=raw,raw_sha256=raw_sha,container_bytes=container_bytes,container_sha256=container_sha,
  filename=str(filename)if filename else None,device_bytes=native_bytes(container_bytes,raw//2,nodes),nodes=nodes,exact=exact)

def preview(old):
 require(old['revision']==REVISION and old['status']=='completed','fixed existing real bulk manifest required')
 lookup={(c['layer'],t['expert'],t['projection']):t for c in old['cases']for t in c['tensors']};rows=[]
 for rank in range(4):
  for layer in rank_spec(rank)['layers']:
   for e in range(4):
    for p in RAW:
     t=lookup.get((layer,rank%2*4+e,p))
     # Known container byte counts are real; unknown trees use a strict upper
     # bound. Huffman cannot be worse than the valid fixed8-bit exponent code.
     rows.append(entry(rank,layer,e,p,t['container_bytes']if t else RAW[p]+288,t['raw_sha256']if t else None,
      t['container_sha256']if t else None,None,False))
 return dict(status='CPU_PREVIEW_UPPER_BOUNDS_NOT_TARGET_CACHE',revision=REVISION,tensors=rows,known_container_sizes=len(lookup),unknown_container_sizes=512-len(lookup),
  caveat='all device sizes conservative tree bounds;64 previously CPU-backed projections have no existing compressed-size evidence; exact cache required on target')

def _raw(oracle,name):
 p,a,b,_=oracle.entry(name)
 with p.open('rb')as f:f.seek(a);data=f.read(b-a)
 require(len(data)==b-a,'partial raw tensor');return data

def _prepare(checkpoint,output,old_manifest=None,old_directory=None,max_seconds=21600):
 from .fast_codec import LIBRARY,compress,prepare as native_prepare
 require(LIBRARY.is_file(),'prebuilt native CPU codec required; no implicit compilation')
 record=read(LIBRARY.with_suffix('.json'));require(record['artifact_sha256']==sha(LIBRARY)and record['source_sha256']==sha(Path(__file__).resolve().parent.parent/'native/cpu_codec.cpp'),'CPU library/source mismatch')
 checkpoint=Path(checkpoint);output=Path(output);output.mkdir(parents=True,exist_ok=False)
 require(read(checkpoint/'download_manifest.json')['revision']==REVISION,'fixed offline checkpoint required')
 oracle=RawOracle(checkpoint);lookup={};rows=[];started=time.monotonic();reused=encoded=0
 if old_manifest is not None:
  require(old_directory is not None,'explicit existing cache directory required')
  old=read(old_manifest);require(old['revision']==REVISION and old['status']=='completed','old cache unverified')
  lookup={(c['layer'],t['expert'],t['projection']):t for c in old['cases']for t in c['tensors']}
 log=(output/'prepare.jsonl').open('x')
 try:
  for rank in range(4):
   for layer in rank_spec(rank)['layers']:
    for e in range(4):
     expert=rank%2*4+e;prefix=f'model.layers.{layer}.block_sparse_moe.experts.{expert}.'
     for p in RAW:
      require(time.monotonic()-started<max_seconds,'bounded CPU preparation wall cap reached; keep partial log')
      t=time.perf_counter();raw=(_raw(oracle,prefix+'w1.weight')+_raw(oracle,prefix+'w3.weight'))if p=='gate_up'else _raw(oracle,prefix+'w2.weight')
      require(len(raw)==RAW[p],'full expert projection required');digest=hashlib.sha256(raw).hexdigest();prior=lookup.get((layer,expert,p))
      if prior:
       require(prior['raw_sha256']==digest,'old cache raw layout mismatch')
       path=Path(old_directory).resolve()/prior['filename'];require(path.is_relative_to(Path(old_directory).resolve()),'unsafe old cache filename')
       require(path.is_file()and sha(path)==prior['container_sha256'],'old cache missing/corrupt; never overwrite it')
       data=path.read_bytes();reused+=1
      else:
       data=compress(raw);path=output/(digest+'.fmbf')
       if path.exists():require(sha(path)==hashlib.sha256(data).hexdigest(),'new cache content-address collision')
       else:
        with path.open('xb')as f:f.write(data)
       encoded+=1
      require(data[:4]==b'FMBF'and struct.unpack_from('<Q',data,8)[0]==len(raw)//2,'invalid FMBF cache')
      decoded=native_prepare(data,256) # Full native CPU decode/CRC/codebook and offset verification, excluded from GPU timing.
      nodes=len(decoded['symbols']);require(hashlib.sha256(decoded['reference']).hexdigest()==digest,'cache decoded raw SHA256 differs')
      del decoded
      row=entry(rank,layer,e,p,len(data),digest,hashlib.sha256(data).hexdigest(),path.resolve(),True,nodes)
      rows.append(row);log.write(json.dumps(dict(**row,CPU_seconds=time.perf_counter()-t,reused=prior is not None))+'\n');log.flush()
      del raw,data
  manifest=dict(status='CPU_full512_prepared',revision=REVISION,tensors=rows,CPU_prepare_seconds_excluded=time.monotonic()-started,reused_sources=reused,newly_encoded_sources=encoded,GPU_runs=0,network_requests=0)
  save(output/'manifest.json',manifest);return manifest
 finally:log.close()

def prepare(checkpoint,output,old_manifest=None,old_directory=None,max_seconds=21600,lock_path=None):
 import fcntl
 require(type(max_seconds)is int and 1<=max_seconds<=21600,'CPU preparation must have a1..21600second wall cap plus external owned supervisor')
 lock=Path(lock_path)if lock_path else Path.home()/'fluxmoe-runs/fluxmoe-authorized-GPU.lock'
 lock.parent.mkdir(parents=True,exist_ok=True)
 with lock.open('a')as fd:
  fcntl.flock(fd.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB) # Excludes our formal GPU/CPU-heavy stages.
  available={l.split(':')[0]:int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines()if l.startswith('MemAvailable:')}
  require(available['MemAvailable']>=8*2**30,'at least8GiB currently available RAM required for bounded per-projection CPU preparation')
  return _prepare(checkpoint,output,old_manifest,old_directory,max_seconds)

def main():
 import argparse
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--old-manifest',type=Path);p.add_argument('--old-directory',type=Path);p.add_argument('--lock-path',type=Path);p.add_argument('--max-seconds',type=int,default=21600);a=p.parse_args()
 prepare(a.checkpoint,a.output,a.old_manifest,a.old_directory,a.max_seconds,a.lock_path);print('FULL512_CPU_CACHE_READY_NO_GPU_OR_NETWORK')
if __name__=='__main__':main()
