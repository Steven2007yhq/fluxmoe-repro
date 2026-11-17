"""Pure-data contracts for pinned Mixtral TP2/PP2/DP1/EP2. No vLLM import."""
import hashlib
import json
from pathlib import Path

REVISION='eba92302a2861cdc0098cc54bc9f17cb2c47eb61'
MODEL='mistralai/Mixtral-8x7B-Instruct-v0.1'
ATOL=RTOL=1e-5
ATTENTION_ATOL=1e-3
ATTENTION_RTOL=1e-2
K1='a9420bf7cc157414e04c337c554476d484123b1b8ff399d0c1eded45552f0a43'

def require(ok,message):
 if not ok:raise ValueError(message)

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb')as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()

def save(path,row):
 with Path(path).open('x')as f:json.dump(row,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')

def read(path):return json.loads(Path(path).read_text())

def source_id():
 root=Path(__file__).resolve().parent.parent
 files=sorted([*root.glob('fluxmoe/**/*.py'),*root.glob('native/*.cu'),*root.glob('native/*.cpp'),*root.glob('native/*.hpp'),*root.glob('sitecustomize.py'),*root.glob('fluxmoe/*source_contract.json')])
 return hashlib.sha256(''.join(str(p.relative_to(root))+' '+sha(p)+'\n'for p in files).encode()).hexdigest()

def rank_spec(global_rank):
 require(type(global_rank)is int and global_rank in range(4),'four distinct global ranks0..3 required')
 pp,tp=divmod(global_rank,2)
 return dict(global_rank=global_rank,pp_rank=pp,tp_rank=tp,ep_rank=tp,
  TP_ranks=[pp*2,pp*2+1],EP_ranks=[pp*2,pp*2+1],PP_ranks=[tp,tp+2],
  layers=list(range(pp*16,(pp+1)*16)),last_PP=pp==1)

def placement(global_rank):
 r=rank_spec(global_rank);tp=r['tp_rank'];experts=list(range(tp*4,(tp+1)*4));projection='gate_up'if tp==0 else'down'
 size=(2 if tp==0 else 1)*14336*4096*2;total=16*4*3*14336*4096*2
 return dict(**r,experts=experts,local_experts=4,attention_heads=16,kv_heads=4,head_dim=128,expert_internal_tp=1,
  cpu_keys=[(local,0,projection)for local in range(16)],cpu_budget_bytes=16*size,
  total_expert_bytes=total,cpu_fraction=16*size/total,global_cpu_fraction=.125)

def validate_config(config,model_config):
 p=config.parallel_config;hf=model_config.hf_config
 for k,v in dict(tensor_parallel_size=2,pipeline_parallel_size=2,data_parallel_size=1,
                decode_context_parallel_size=1,prefill_context_parallel_size=1).items():
  require(getattr(p,k,1)==v,'TP2/PP2/DP1 topology required: '+k)
 require(p.enable_expert_parallel is True,'actual EP must be enabled')
 for name in ('enable_eplb','enable_dbo'):
  require(not getattr(p,name,False),'unsupported '+name)
 require(getattr(p,'expert_placement_strategy','linear')=='linear','linear expert placement required')
 require(getattr(p,'enable_batch_sharded_sampling',None)is False,'batch-sharded sampling must be explicitly disabled')
 require(getattr(p,'distributed_executor_backend','mp')in('mp',None),'local mp executor required')
 require(getattr(p,'ubatch_size',0)in(0,1),'no microbatch overlap')
 require(getattr(getattr(p,'eplb_config',None),'num_redundant_experts',0)==0,'no redundant experts')
 for name,value in dict(num_hidden_layers=32,num_local_experts=8,hidden_size=4096,intermediate_size=14336,
                        num_attention_heads=32,num_key_value_heads=8,vocab_size=32000,num_experts_per_tok=2).items():
  require(getattr(hf,name,None)==value,'pinned Mixtral geometry required: '+name)
 require(hf.architectures==['MixtralForCausalLM'],'only pinned Mixtral supported')
 require(model_config.enforce_eager and str(model_config.dtype)in('torch.bfloat16','bfloat16'),'eager BF16 required')
 require(getattr(model_config,'quantization',None)is None and not getattr(model_config,'enable_sleep_mode',False),'quantization/sleep unsupported')
 for k in ('lora_config','speculative_config','kv_transfer_config','weight_transfer_config'):
  require(getattr(config,k,None)is None,'unsupported '+k)
 for k in ('mode','cudagraph_mode'):
  v=getattr(config.compilation_config,k,None);require(getattr(v,'value',v)==0,'compilation/cudagraph must beNONE')
 require(getattr(getattr(config.compilation_config,'pass_config',None),'enable_sp',False)is False,'V2 PP2 sequence parallel pass must be disabled')
 require(config.kernel_config.moe_backend=='triton','unshuffled Triton backend required')
 backend=getattr(getattr(config,'attention_config',None),'backend',None)
 require(getattr(backend,'name',backend)=='TRITON_ATTN','explicit Triton attention required')
 require(not getattr(config.scheduler_config,'async_scheduling',False),'async scheduling unsupported')
 cache=config.cache_config
 require(getattr(cache,'cache_dtype','auto')in('auto','bfloat16'),'BF16 KV required')
 require(not getattr(cache,'enable_prefix_caching',False),'prefix caching outside fixed correctness protocol')
 require(getattr(cache,'kv_offloading_size',None)is None,'native KV offload unsupported')
 off=getattr(config,'offload_config',None)
 require(getattr(off,'cpu_offload_gb',0)==0 and getattr(getattr(off,'prefetch',None),'offload_group_size',0)==0,'native vLLM expert offloading cannot overlap this adapter')
 require(str(getattr(config.load_config,'device',None)or getattr(config.device_config,'device','cuda')).split(':')[0]=='cuda','CUDA model config required')

def validate_groups(global_rank,tp_rank,ep_rank,pp_rank,tp_ranks,ep_ranks,pp_ranks,dp_size):
 r=rank_spec(global_rank)
 require((tp_rank,ep_rank,pp_rank)==(r['tp_rank'],r['ep_rank'],r['pp_rank']),'global/TP/EP/PP rank identity differs')
 require(list(tp_ranks)==r['TP_ranks']and list(ep_ranks)==r['EP_ranks']and list(pp_ranks)==r['PP_ranks']and dp_size==1,'actual groups differ from pinned4rank mapping')
 return placement(global_rank)

def prompt_hash(ids):
 require(ids and all(type(i)is int and 0<=i<32000 for i in ids),'invalid pinned-model token IDs')
 return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def kv_geometry(max_len,kv_bytes,block=16):
 require(type(max_len)is int and max_len>0 and type(kv_bytes)is int and kv_bytes>0 and block==16,'invalid bounded KV geometry')
 per_token=16*2*4*128*2 # 16 stage layers * K/V *4 local KV heads *128 *BF16
 page=block*per_token;blocks=kv_bytes//page;needed=(max_len+block-1)//block
 require(blocks>=needed,'TP2 KV budget cannot hold one declared max-model-len request')
 return dict(bytes_per_token_per_rank=per_token,page_bytes_per_rank=page,budget_bytes_per_rank=kv_bytes,
  predicted_payload_blocks=blocks,predicted_token_capacity=blocks*block,minimum_context_blocks=needed,
  scope='payload geometry preflight; actual tensors/blocks/backend separately checked after allocation')

def emitted_tokens(records):
 fields=('prompt_token_ids','token_ids','finished','finish_reason','stop_reason')
 return [{key:row[key]for key in fields}for row in records]

class Alignment:
 def __init__(self):self.round=None;self.by_internal={};self.progress={}
 def begin(self,round_id,rows):
  require(self.round is None,'previous logical batch not finalized')
  require(rows and len({r['ordinal']for r in rows})==len(rows),'duplicate ordinal')
  require(sorted(r['ordinal']for r in rows)==list(range(len(rows))),'noncontiguous ordinal')
  require(len({r['internal_id']for r in rows})==len(rows)and len({r['external_id']for r in rows})==len(rows),'duplicate request ID')
  for r in rows:require(prompt_hash(r['prompt_token_ids'])==r['prompt_sha256'],'admission prompt identity mismatch')
  self.round=round_id;self.by_internal={r['internal_id']:dict(r)for r in rows};self.progress={k:0 for k in self.by_internal}
 def batch(self,ids,starts,counts,prefilling,scheduled):
  require(self.round is not None,'real work outside registered logical batch')
  require(len(ids)==len(starts)==len(counts)==len(prefilling)and len(ids)==len(set(ids)),'invalid actual input batch')
  require(set(ids)==set(scheduled),'InputBatch/scheduler request coverage differs')
  require(ids,'empty actual model batch unsupported')
  rows=[]
  for internal,start,count,pre in zip(ids,starts,counts,prefilling):
   require(internal in self.by_internal,'unregistered internal request ID; never strip suffix or infer by length')
   spec=self.by_internal[internal];require(type(start)is int and type(count)is int and count>0,'invalid token position/count')
   require(start==self.progress[internal]and count==scheduled[internal],'missing/replayed/reordered token history or scheduler count mismatch')
   prompt_len=len(spec['prompt_token_ids']);require(bool(pre)==(start<prompt_len),'prefill state differs from admitted prompt')
   rows.append(dict(round=self.round,ordinal=spec['ordinal'],internal_id=internal,external_id=spec['external_id'],
       input_start=start,input_end=start+count,query_tokens=count,prompt_len=prompt_len,is_prefilling=bool(pre)))
   self.progress[internal]=start+count
  decode=[r for r in rows if not r['is_prefilling']]
  require(all(r['query_tokens']==1 for r in decode),'speculative/multitoken decode unsupported')
  return dict(requests=rows,scheduled_tokens=sum(counts),scheduled_requests=len(rows),decode_active=len(decode),
    pure_decode=bool(rows)and len(decode)==len(rows),has_prefill=any(r['is_prefilling']for r in rows))
 def finish(self):
  require(self.round is not None,'logical batch already ended')
  result=dict(round=self.round,requests=list(self.by_internal.values()),progress=dict(self.progress))
  self.round=None;self.by_internal={};self.progress={};return result

