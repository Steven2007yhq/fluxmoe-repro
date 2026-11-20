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

def resident_layers(arm):
 from fluxmoe.tp2pp1.static_placement import O_FIRST_CPU_LAYER

 return list(range(O_FIRST_CPU_LAYER[arm]))if arm in O_FIRST_CPU_LAYER else[]

def expected(rank,arm='B'):
 keys=cpu_keys(rank,arm);resident=resident_layers(arm)
 require(len(keys)==(8*(32-len(resident))if resident else 32),'CPU-backed projections per rank differ from the static arm')
 cpu=set(keys)
 # 每个非常驻层按投影与后端分组，各组一条加载流、一次 RAW 等待；首次前向里最先用到两块共用缓冲的两层没有 WAR 等待
 groups=[0 if l in resident else sum(len({TensorKey(l,e,p)in cpu for e in range(4)})for p in RAW)for l in range(32)]
 paged=[g for l,g in enumerate(groups)if l not in resident]
 compressed=256-len(keys)-8*len(resident)
 return dict(global_rank=rank,arm=arm,forwards=1,projection_tensors=256,cpu_keys=[key_text(k)for k in keys],
             cpu_tensors=len(keys),compressed_tensors=compressed,h2d_copies=len(keys),decode_launches=compressed,
             h2d_bytes=sum(RAW[k.projection]for k in keys),
             RAW_waits=sum(groups),WAR_waits=sum(groups),WAR_waits_first_forward=sum(paged[2:]))

def _compute(rows,arm,*,exact):
 rows=remap_rows(rows,exact=exact);ranks={}
 for rank in (0,1):
  specs={TensorKey(r['global_layer'],r['local_expert'],r['projection']):TensorSpec(TensorKey(r['global_layer'],r['local_expert'],r['projection']),r['raw_bytes'],native_bytes(r['container_bytes'],r['raw_bytes']//2))for r in rows if r['global_rank']==rank}
  require(len(specs)==256,'complete256 projection sources per rank required')
  cpu=set(cpu_keys(rank,arm));work=expected(rank,arm);resident=resident_layers(arm)
  # vLLM-O 的 CPU 层多于 7 GiB/rank 的共同上限，按其实际 CPU 字节设上限
  cap=work['h2d_bytes']if resident else CPU_CAP_BYTES
  budget=Budget(int(GPU_TOTAL*.9),rank_weights(rank)['dense_BF16_bytes'],KV_BYTES,2*2**30,cpu_cap=cap)
  state=ResidencyState(specs.values(),resident,cpu,cap);account=budget.account(specs,state.backends)
  require(account['fits'] and account['pinned_CPU_bytes']==work['h2d_bytes'],'PP1 planned GPU/CPU budget or backing differs')
  plan=dict(**encode_state(state),resident_layers=resident,budget=account,per_layer=[dict(global_layer=l,resident=l in resident,CPU_keys=[key_text(k)for k in sorted(cpu)if k.layer==l],reason=f'frozen static {arm}; no actuation')for l in range(32)])
  ranks[str(rank)]=dict(rank_spec=rank_spec(rank),budget_parameters=asdict(budget),plan=plan,expected_per_forward=work)
 works=[r['expected_per_forward']for r in ranks.values()];cpu_total=sum(r['plan']['budget']['pinned_CPU_bytes']for r in ranks.values())
 require(resident_layers(arm)or cpu_total==GLOBAL_CPU_BYTES,'global backing must remain10.5GiB')
 cap=ranks['0']['budget_parameters']['cpu_cap']
 policy={'A':'H_last_four_global_layers_CPU','B':'distributed_one_gate_up_and_one_down_per_layer'}.get(arm)or f'vLLM_O_last_{32-len(resident_layers(arm))}_global_layers_CPU_others_BF16_resident'
 return dict(protocol=f'tp2pp1-static-{arm.lower()}-cache512-v1'if exact else'tp2pp1-source-size-preview-not-executable',revision=REVISION,source_id=SOURCE,exact_sources=exact,ranks=ranks,cache_manifest_sha256=CACHE_SHA if exact else None,formal_performance_allowed=False,controlled_correctness_only=True,rank_view={'0':[0,2],'1':[1,3]},static_placement=dict(arm=arm,policy=policy,execution_allowed=exact,cache_manifest_verified=exact,global_actual_cpu_bytes=cpu_total,common_per_rank_cpu_cap_bytes=cap,sum_per_rank_caps_bytes=2*cap,cap_sum_is_actual_usage=False,global_projection_tensors=512,global_cpu_projection_tensors=sum(w['cpu_tensors']for w in works),global_decode_launches_per_forward=sum(w['decode_launches']for w in works),global_h2d_copies_per_forward=sum(w['h2d_copies']for w in works),global_h2d_bytes_per_forward=cpu_total,version=0,residents=resident_layers(arm),migrations=0,original_projection_order=['gate_up','down'],stream_priority=0,fixed_topology=dict(TP=2,PP=1,EP=2,DP=1,world_size=2)))

def load_exact(cache,arm):
 from fluxmoe.tp2pp1.static_placement import O_FIRST_CPU_LAYER

 require(arm in ('A','B',*O_FIRST_CPU_LAYER),'unknown short PP1 placement')
 b=Path(cache).read_bytes();require(hashlib.sha256(b).hexdigest()==CACHE_SHA,'cache512 manifest SHA differs')
 m=json.loads(b);require(m['status']=='CPU_full512_prepared'and m['revision']==REVISION,'exact cache not prepared')
 return m,_compute(m['tensors'],arm,exact=True)

def build_from_file(cache,arm='B'):
 return load_exact(cache,arm)[1]

def preview_from_size_ledger(rows,arm='B'):
 return _compute(rows,arm,exact=False)
