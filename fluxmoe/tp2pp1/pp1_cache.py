"""Two-rank view of immutable 512-container PP2 cache. No payload creation or encoding."""
from dataclasses import asdict
import hashlib,json
from pathlib import Path
from fluxmoe.tp2pp1.pp1_contract import SOURCE,REVISION,rank_spec,rank_weights,require
from fluxmoe.tp2pp1.pp1_policy import RAW,Budget,TensorKey,TensorSpec,ResidencyState,encode_state,key_text,native_bytes
CACHE_SHA='52ba964e6f94a18215bcb59f957bd47cf868f5e3ddf1c5bf855cea9ce94a0325'
GPU_TOTAL=47699722240
KV_BYTES=34*2**20
CPU_CAP_BYTES=7*2**30
GLOBAL_CPU_BYTES=21*2**29

def remap_rows(rows,*,exact):
 from fluxmoe.tp2pp1.static_placement import _rows
 _rows(rows,exact)
 result=[]
 for row in rows:
  old=row['global_rank'];new=old%2
  # Every original field except rank is retained; old rank is explicitly preserved.
  result.append(dict(row,global_rank=new,source_global_rank=old))
 require(len({(r['global_rank'],r['global_layer'],r['local_expert'],r['projection'])for r in result})==512,'non-bijective cache rank view')
 return result

def cache_view(manifest):
 require(manifest['status']=='CPU_full512_prepared'and manifest['revision']==REVISION,'frozen exact cache manifest required')
 return dict(manifest,tensors=remap_rows(manifest['tensors'],exact=True),rank_view=dict(TP=2,PP=1,EP=2,world_size=2,source_rank_groups={'0':[0,2],'1':[1,3]},source_manifest_sha256=CACHE_SHA,payloads_modified=False))

def cpu_keys(rank,arm):
 from fluxmoe.tp2pp1.static_placement import cpu_key

 return [TensorKey(layer,expert,projection)
         for layer in rank_spec(rank)['layers'] for expert in range(4) for projection in RAW
         if cpu_key(arm,rank+2*(layer//16),layer,expert,projection)]

def expected(rank,arm='B'):
 keys=cpu_keys(rank,arm)
 require(len(keys)==32,'32 CPU-backed projections per rank required')
 groups_per_layer=2 if arm=='A' else 3
 return dict(global_rank=rank,arm=arm,forwards=1,projection_tensors=256,cpu_keys=[key_text(k)for k in keys],
             cpu_tensors=32,compressed_tensors=224,h2d_copies=32,decode_launches=224,
             h2d_bytes=sum(RAW[k.projection]for k in keys),
             RAW_waits=32*groups_per_layer,WAR_waits=32*groups_per_layer,WAR_waits_first_forward=30*groups_per_layer)

def _compute(rows,arm,*,exact):
 rows=remap_rows(rows,exact=exact);ranks={}
 for rank in (0,1):
  specs={TensorKey(r['global_layer'],r['local_expert'],r['projection']):TensorSpec(TensorKey(r['global_layer'],r['local_expert'],r['projection']),r['raw_bytes'],native_bytes(r['container_bytes'],r['raw_bytes']//2))for r in rows if r['global_rank']==rank}
  require(len(specs)==256,'complete256 projection sources per rank required')
  cpu=set(cpu_keys(rank,arm));work=expected(rank,arm)
  budget=Budget(int(GPU_TOTAL*.9),rank_weights(rank)['dense_BF16_bytes'],KV_BYTES,2*2**30,cpu_cap=CPU_CAP_BYTES)
  state=ResidencyState(specs.values(),cpu_keys=cpu,cpu_budget_bytes=CPU_CAP_BYTES);account=budget.account(specs,state.backends)
  require(account['fits'] and account['pinned_CPU_bytes']==work['h2d_bytes'],'PP1 planned GPU/CPU budget or backing differs')
  plan=dict(**encode_state(state),resident_layers=[],budget=account,per_layer=[dict(global_layer=l,resident=False,CPU_keys=[key_text(k)for k in sorted(cpu)if k.layer==l],reason=f'frozen static {arm}; no actuation')for l in range(32)])
  ranks[str(rank)]=dict(rank_spec=rank_spec(rank),budget_parameters=asdict(budget),plan=plan,expected_per_forward=work)
 require(sum(r['plan']['budget']['pinned_CPU_bytes']for r in ranks.values())==GLOBAL_CPU_BYTES,'global backing must remain10.5GiB')
 return dict(protocol=f'tp2pp1-static-{arm.lower()}-cache512-v1'if exact else'tp2pp1-source-size-preview-not-executable',revision=REVISION,source_id=SOURCE,exact_sources=exact,ranks=ranks,cache_manifest_sha256=CACHE_SHA if exact else None,formal_performance_allowed=False,controlled_correctness_only=True,rank_view={'0':[0,2],'1':[1,3]},static_placement=dict(arm=arm,policy='H_last_four_global_layers_CPU'if arm=='A' else'distributed_one_gate_up_and_one_down_per_layer',execution_allowed=exact,cache_manifest_verified=exact,global_actual_cpu_bytes=GLOBAL_CPU_BYTES,common_per_rank_cpu_cap_bytes=CPU_CAP_BYTES,sum_per_rank_caps_bytes=2*CPU_CAP_BYTES,cap_sum_is_actual_usage=False,global_projection_tensors=512,global_cpu_projection_tensors=64,global_decode_launches_per_forward=448,global_h2d_copies_per_forward=64,global_h2d_bytes_per_forward=GLOBAL_CPU_BYTES,version=0,residents=[],migrations=0,original_projection_order=['gate_up','down'],stream_priority=0,fixed_topology=dict(TP=2,PP=1,EP=2,DP=1,world_size=2)))

def load_exact(cache,arm):
 require(arm in ('A','B'),'unknown short PP1 placement')
 b=Path(cache).read_bytes();require(hashlib.sha256(b).hexdigest()==CACHE_SHA,'cache512 manifest SHA differs')
 m=json.loads(b);require(m['status']=='CPU_full512_prepared'and m['revision']==REVISION,'exact cache not prepared')
 return m,_compute(m['tensors'],arm,exact=True)

def build_from_file(cache,arm='B'):
 return load_exact(cache,arm)[1]

def preview_from_size_ledger(rows,arm='B'):
 return _compute(rows,arm,exact=False)
