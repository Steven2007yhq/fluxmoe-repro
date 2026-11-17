"""Offline admission with exact external/internal IDs and scoped abort cleanup."""
from .ep2_contract import require,prompt_hash
from contextlib import nullcontext
BATCH_PROTOCOL='pause-keep/enqueue-all/exact-internal-ID-map/resume/wait-v2'

def generate_aligned_batch(llm,token_prompts,sampling,round_id,on_admitted,*,phase_recorder=None):
 def span(stage):return phase_recorder.span('batch_'+stage,logical_round=round_id)if phase_recorder is not None else nullcontext()
 def measured(stage,action):
  with span(stage):return action()
 require(token_prompts and all(set(p)=={'prompt_token_ids'}for p in token_prompts),'explicit native-tokenized prompts required')
 engine=llm.llm_engine;require(not engine.has_unfinished_requests(),'previous batch not drained')
 processor=engine.output_processor;before=set(processor.request_states);require(not before,'output processor retains previous requests')
 core=engine.engine_core;paused=False;rows=[];ids=[]
 try:
  measured('pause_keep',lambda:core.call_utility('pause_scheduler','keep',False));paused=True
  require(core.call_utility('is_scheduler_paused')is True,'pause not observed')
  ids=measured('enqueue_tokenized_requests',lambda:llm.enqueue(token_prompts,sampling,use_tqdm=False))
  require(len(ids)==len(token_prompts)==len(set(ids)),'incomplete/duplicate admission')
  with span('exact_frontend_ID_mapping'):
   for ordinal,(external,prompt)in enumerate(zip(ids,token_prompts)):
    internal=list(processor.external_req_ids[external]);require(len(internal)==1,'n>1 or ambiguous internal request mapping unsupported')
    state=processor.request_states[internal[0]];tokens=prompt['prompt_token_ids']
    require(state.external_req_id==external and state.prompt_token_ids==tokens,'actual frontend prompt/request identity differs')
    rows.append(dict(ordinal=ordinal,external_id=external,internal_id=internal[0],prompt_token_ids=tokens,prompt_sha256=prompt_hash(tokens)))
  require(set(processor.request_states)-before=={r['internal_id']for r in rows},'unowned request appeared during controlled admission')
  require(core.call_utility('is_scheduler_paused')is True,'scheduler resumed before registration')
  measured('all_rank_ID_registration_RPC',lambda:on_admitted(round_id,rows))
 except BaseException as original:
  # IDs come from this isolated engine's actual new output states, never pkill.
  owned=list(set(processor.request_states)-before)
  try:
   if owned:measured('owned_admission_abort',lambda:engine.abort_request(owned,internal=True))
  except BaseException as exc:original.add_note('owned admission abort failed: '+repr(exc))
  finally:
   if paused:
    paused=False
    try:measured('resume_after_admission_failure',lambda:core.call_utility('resume_scheduler'))
    except BaseException as exc:original.add_note('resume failed: '+repr(exc))
  raise
 finally:
  if paused:measured('resume_for_execution',lambda:core.call_utility('resume_scheduler'))
 try:
  outputs=measured('wait_request_completion',lambda:llm.wait_for_completion(use_tqdm=False))
  require(not engine.has_unfinished_requests()and len(outputs)==len(ids),'incomplete request drain')
  by_id={o.request_id:o for o in outputs};require(len(by_id)==len(ids)and set(by_id)==set(ids),'returned output request IDs differ')
  ordered=[by_id[r['external_id']]for r in rows]
  require(all(o.prompt_token_ids==r['prompt_token_ids']for o,r in zip(ordered,rows)),'returned prompt history differs')
 except BaseException as original:
  owned=[r['internal_id']for r in rows if r['internal_id']in processor.request_states]
  try:
   if owned:measured('owned_wait_abort',lambda:engine.abort_request(owned,internal=True))
  except BaseException as exc:original.add_note('owned wait/drain abort failed: '+repr(exc))
  raise
 return ordered,dict(round=round_id,batch_protocol=BATCH_PROTOCOL,requests=rows)

