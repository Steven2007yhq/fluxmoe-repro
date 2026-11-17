"""One offline batch, admitted in full before the pinned vLLM scheduler runs.

The SyncMPClient can process requests while the frontend tokenizes the rest.
Pause/queue/resume is applied identically to resident and paged engines. The
whole helper, including tokenization and utility RPCs, belongs in batch timing.
It does not reset KV, synchronize individual layers, or change sampling.
"""
from __future__ import annotations

BATCH_PROTOCOL = 'pause-keep-no-cache-clear/enqueue-all/resume/wait-v1'


def generate_batch(llm, prompts, sampling_params):
    prompts = list(prompts)
    if len(prompts) != 3:
        raise ValueError('the frozen offline workload requires three prompts')
    engine = llm.llm_engine
    if engine.has_unfinished_requests():
        raise RuntimeError('previous batch must be drained before admission')
    core = engine.engine_core
    core.call_utility('pause_scheduler', 'keep', False)
    try:
        if core.call_utility('is_scheduler_paused') is not True:
            raise RuntimeError('scheduler pause not observed')
        ids = llm.enqueue(prompts, sampling_params, use_tqdm=False)
        if len(ids) != 3 or len(set(ids)) != 3:
            raise RuntimeError('incomplete/duplicate frontend admission')
        if not core.call_utility('is_scheduler_paused'):
            raise RuntimeError('scheduler resumed before complete admission')
    finally:
        core.call_utility('resume_scheduler')
    outputs = llm.wait_for_completion(use_tqdm=False)
    if engine.has_unfinished_requests() or len(outputs) != 3:
        raise RuntimeError('incomplete batch drain')
    if {row.request_id for row in outputs} != set(ids):
        raise RuntimeError('request ownership changed in offline batch')
    return outputs
