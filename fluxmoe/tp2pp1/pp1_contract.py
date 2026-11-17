"""TP2/PP1/EP2 cache-only specialization; frozen candidate source is unchanged."""
import os
from fluxmoe.ep2_contract import *

SOURCE='56cf07cf18e034e13b1b232003975f771f297db04885ccae90b0355e48e25713'

def rank_spec(rank):
 require(type(rank)is int and rank in (0,1),'PP1 global rank must be0/1')
 return dict(global_rank=rank,tp_rank=rank,ep_rank=rank,pp_rank=0,TP_ranks=[0,1],EP_ranks=[0,1],PP_ranks=[rank],layers=list(range(32)),last_PP=True)

def rank_weights(rank):
 spec=rank_spec(rank);expert=32*4*3*14336*4096*2
 attention=32*((2048+512+512)*4096*2+4096*2048*2)
 norm_router=32*(8*4096*2+2*4096*2);vocab=2*16000*4096*2+4096*2
 return dict(**spec,expert_BF16_bytes=expert,attention_BF16_bytes=attention,layer_norm_router_BF16_bytes=norm_router,vocab_final_norm_BF16_bytes=vocab,dense_BF16_bytes=attention+norm_router+vocab,dense_parameters=163,resident_weight_bytes=expert+attention+norm_router+vocab)

def validate_start_environment():
 expected={'FLUXMOE_ENABLE_TP2PP1_CACHE':'1','FLUXMOE_ENABLE_TP2_PP2_EP2':'0','FLUXMOE_ENABLE_TP2_EP2':'0','FLUXMOE_ENABLE_PAPER_DYNAMIC':'1','FLUXMOE_PAPER_CONTROLLED_TRANSITIONS':'1'}
 require(all(os.environ.get(k)==v for k,v in expected.items()),'new PP1 selector required and legacy topology selectors must be off')
 return expected

def validate_fence(rows):
 require(isinstance(rows,list)and sorted(r['global_rank']for r in rows)==[0,1],'exact two-rank fence required')
 require(all(r['all_local_streams_completed']is True and r['PP_send_handles_remaining']==0 for r in rows),'both devices/owned sends must complete')
 return sorted(rows,key=lambda r:r['global_rank'])

def ranks(rows):
 require(isinstance(rows,list)and sorted(r['global_rank']for r in rows)==[0,1],'exact two global ranks required')
 return sorted(rows,key=lambda r:r['global_rank'])

def external_environment_state():
 keys=('LD_PRELOAD','CUDA_INJECTION64_PATH','CUDA_INJECTION32_PATH','NVTX_INJECTION64_PATH','NVTX_INJECTION32_PATH','FLUXMOE_MATERIALIZATION_TRACE','FLUXMOE_LAYER_TRACE')
 injection={k:os.environ.get(k)for k in keys}
 require(not any(injection.values()),'external profiler/diagnostic injection forbidden')
 require(os.environ.get('CUDA_LAUNCH_BLOCKING')in(None,'','0'),'global CUDA launch blocking forbidden')
 return dict(injection_environment=injection,external_profiler=False,numeric_observation_scope='two explicit qualification batches, removed before clean replay')
