"""Isolated backend probe on one PP rank at a time, correctness diagnosis only."""
def probe(worker,target_pp_rank,samples=20,warmup=5):
 import os
 from vllm.distributed import get_pp_group
 rank=get_pp_group().rank_in_group
 if rank!=target_pp_rank:return dict(pp_rank=rank,applicable=False)
 if os.environ.get('FLUXMOE_MATERIALIZATION_TRACE')!='1':raise RuntimeError('explicit diagnostic mode required')
 if not(2<=samples<=100 and 1<=warmup<=20):raise ValueError('bounded diagnostic sample budget required')
 controller=getattr(worker.model_runner.get_model(),'_fluxmoe_controller',None)
 if controller is None or controller.pager is None:return dict(pp_rank=rank,applicable=False,reason='resident has no paging sources')
 pager=controller.pager
 if pager._active or controller.adapter._active:raise RuntimeError('probe requires no active model iteration')
 pager.synchronize();torch=pager._torch;rows=[]
 streams=[torch.cuda.Stream(device=pager.device,priority=0)for _ in range(2)]
 control=torch.cuda.Stream(device=pager.device,priority=0)
 begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
 done=[torch.cuda.Event(),torch.cuda.Event()]
 for layer in range(pager.layers):
  for backend in ('cpu','compressed'):
   keys=[key for key in sorted(set(pager._host)|set(pager._sources),key=lambda k:(k.layer,k.expert,k.projection))
         if key.layer==layer and ((key in pager.cpu_keys)==(backend=='cpu'))]
   if not keys:continue
   def window():
    begin.record(control)
    for stream in streams:stream.wait_event(begin)
    for key in keys:
     stream=streams[0 if key.projection=='gate_up'else 1]
     destination=pager._views[key.projection][layer][key.expert]
     if backend=='cpu':
      with torch.cuda.stream(stream):destination.copy_(pager._host[key],non_blocking=True)
     else:pager._sources[key].decode_into(destination.data_ptr(),stream.cuda_stream,pager._raw_sizes[key.projection])
    for stream,event in zip(streams,done):event.record(stream);control.wait_event(event)
    end.record(control);end.synchronize();return begin.elapsed_time(end)
   for _ in range(warmup):window()
   times=[window()for _ in range(samples)]
   rows.append(dict(local_layer=layer,backend=backend,samples_ms=times,raw_bytes=sum(pager._raw_sizes[k.projection]for k in keys),
     tensors=len(keys),stream_priorities=[0,0,0]))
 pager.synchronize()
 return dict(pp_rank=rank,applicable=True,rows=rows,scope='one selected PP rank; other ranks idle; H2D and decoder measured separately without model compute',
  excludes='source setup/pinning/encoding/mapping/initialization; diagnostics only, not unprofiled E2E')

