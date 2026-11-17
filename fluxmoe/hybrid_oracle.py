"""Independent raw-safetensors oracle for expert ownership AND dense TP slices."""
import hashlib
import json
import mmap
from pathlib import Path
import struct
from .hybrid_contract import require,rank_spec

class RawOracle:
 def __init__(self,checkpoint):
  self.root=Path(checkpoint);self.index=json.loads((self.root/'model.safetensors.index.json').read_text())['weight_map'];self.headers={}
 def entry(self,name):
  filename=self.index[name];require(Path(filename).name==filename,'unsafe checkpoint shard')
  path=self.root/filename
  if filename not in self.headers:
   with path.open('rb')as f:
    size=struct.unpack('<Q',f.read(8))[0];require(0<size<=128*2**20,'invalid safetensors header size')
    self.headers[filename]=(8+size,json.loads(f.read(size)))
  base,header=self.headers[filename];e=header[name];a,b=e['data_offsets']
  require(e['dtype']=='BF16'and 0<=a<b and base+b<=path.stat().st_size,'invalid BF16 tensor offsets')
  require((b-a)==__import__('math').prod(e['shape'])*2,'BF16 shape/byte mismatch')
  return path,base+a,base+b,e['shape']
 def update(self,digest,name,rows=None,cols=None):
  path,start,end,shape=self.entry(name)
  with path.open('rb')as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)as mapping:
   view=memoryview(mapping)
   try:
    if rows is None and cols is None:
     for pos in range(start,end,8*2**20):digest.update(view[pos:min(end,pos+8*2**20)])
    else:
     require(len(shape)==2,'matrix slicing required');height,width=shape
     lo,hi=rows if rows is not None else(0,height);left,right=cols if cols is not None else(0,width)
     require(0<=lo<hi<=height and 0<=left<right<=width,'TP slice outside original tensor')
     for row in range(lo,hi):digest.update(view[start+(row*width+left)*2:start+(row*width+right)*2])
   finally:view.release()

def dense_slices(rank,hidden=4096,heads=32,kv_heads=8,head_dim=128,vocab=32000,layers=32):
 require(rank in(0,1)and hidden==heads*head_dim and heads%2==kv_heads%2==vocab%2==0,'invalid TP2 geometry')
 result={}
 def entry(target,source,rows=None,cols=None):result.setdefault(target,[]).append((source,rows,cols))
 for name in ('model.embed_tokens.weight','lm_head.weight'):entry(name,name,(rank*vocab//2,(rank+1)*vocab//2))
 entry('model.norm.weight','model.norm.weight')
 for layer in range(layers):
  prefix=f'model.layers.{layer}.'
  for kind,num_heads in [('q',heads),('k',kv_heads),('v',kv_heads)]:
   n=num_heads*head_dim//2;entry(prefix+'self_attn.qkv_proj.weight',prefix+'self_attn.'+kind+'_proj.weight',(rank*n,(rank+1)*n))
  entry(prefix+'self_attn.o_proj.weight',prefix+'self_attn.o_proj.weight',cols=(rank*hidden//2,(rank+1)*hidden//2))
  for name in ('input_layernorm.weight','post_attention_layernorm.weight','block_sparse_moe.gate.weight'):entry(prefix+name,prefix+name)
 return result

def expected_hashes(checkpoint,global_rank):
 spec=rank_spec(global_rank);rank=spec['tp_rank']
 oracle=RawOracle(checkpoint);dense={};experts=[]
 for name,slices in stage_dense_slices(global_rank).items():
  digest=hashlib.sha256()
  for source,rows,cols in slices:oracle.update(digest,source,rows,cols)
  dense[name]=digest.hexdigest()
 for layer in spec['layers']:
  first,second=hashlib.sha256(),hashlib.sha256()
  for expert in range(rank*4,(rank+1)*4):
   p=f'model.layers.{layer}.block_sparse_moe.experts.{expert}.'
   oracle.update(first,p+'w1.weight');oracle.update(first,p+'w3.weight');oracle.update(second,p+'w2.weight')
  experts.append(dict(layer=layer,w13_sha256=first.hexdigest(),w2_sha256=second.hexdigest()))
 return dict(experts=experts,dense=dense,scope='independent raw shard bytes; Q/K/V row slices, O columns, vocab rows; norms/router replicated')


def stage_dense_slices(global_rank):
 spec=rank_spec(global_rank)
 # vLLM0.29 Mixtral constructs embed_tokens/norm/lm_head on BOTH stages.
 # Count and hash even the PP-inactive copies rather than assuming removal.
 return {name:parts for name,parts in dense_slices(spec['tp_rank']).items()
  if not name.startswith('model.layers.')or int(name.split('.')[2])in spec['layers']}
