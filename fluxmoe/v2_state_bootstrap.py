"""Preload the observed V2 state-write kernels before PP peer waits.

Use owned temporary RequestState buffers with the exact fixed engine geometry;
never mutate the actual model runner's request state. All work is initialization
only and checked before the four-rank Gloo barrier.
"""
def prewarm_v2_state_kernels(config,device):
    import time
    import torch
    from vllm.distributed import get_pp_group
    from vllm.v1.worker.gpu.states import RequestState
    started=time.perf_counter()
    geometry=dict(max_num_reqs=config.scheduler_config.max_num_seqs,
        max_model_len=config.model_config.max_model_len,
        max_num_batched_tokens=config.scheduler_config.max_num_batched_tokens,
        num_speculative_steps=0,vocab_size=config.model_config.get_vocab_size())
    state=RequestState(**geometry,device=device)
    key='__fluxmoe_owned_kernel_bootstrap__'
    state.add_request(key,prompt_len=2,all_token_ids=[1,2],num_computed_tokens=0,max_tokens=8)
    index=state.req_id_to_index[key]
    state.apply_staged_writes()
    torch.cuda.synchronize(device)
    tokens=state.all_token_ids.gpu[index,:2].cpu().tolist()
    length=int(state.total_len.gpu[index].item())
    computed=int(state.num_computed_tokens.gpu[index].item())
    if tokens!=[1,2]or length!=2 or computed!=0:
        raise RuntimeError('owned RequestState bootstrap GPU writes differ from expected values')
    del state
    torch.cuda.synchronize(device)
    torch.distributed.barrier(group=get_pp_group().cpu_group)
    return dict(status='passed',geometry=geometry,checked_original_values=dict(tokens=tokens,total_len=length,num_computed_tokens=computed),
        owned_temporary_state=True,real_runner_state_mutated=False,all_rank_CPU_barrier_completed=True,
        seconds_excluded=time.perf_counter()-started,
        scope='V2 StagedWriteTensor stride1 and max-model-len signatures before real PP warmup; not request/model correctness')
