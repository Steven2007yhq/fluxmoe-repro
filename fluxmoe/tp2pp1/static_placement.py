"""Frozen four-rank static H/distributed placement; CPU-only planning.

Only build_from_file() yields a target-loadable plan.  A retained source-size
ledger can exercise the same arithmetic, but is deliberately not a cache
manifest and its result is rejected by the existing exact-source loader.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re

SCHEMA = 'mixtral-static-placement-v1'
SOURCE = '56cf07cf18e034e13b1b232003975f771f297db04885ccae90b0355e48e25713'
CACHE_SHA = '52ba964e6f94a18215bcb59f957bd47cf868f5e3ddf1c5bf855cea9ce94a0325'
REVISION = 'eba92302a2861cdc0098cc54bc9f17cb2c47eb61'
GPU_TOTAL = 47699722240
KV_BYTES = 17 * 2**20
RUNTIME_RESERVE_BYTES = 2 * 2**30
CPU_CAP_BYTES = 21 * 2**28  # 5.25 GiB per-rank common cap, not actual usage.
GLOBAL_CPU_BYTES = 21 * 2**29  # 10.5 GiB actual expert backing in either arm.
RAW = {'gate_up': 234881024, 'down': 117440512}
ENVIRONMENT = {'FLUXMOE_PAPER_CONTROLLED_TRANSITIONS': '1'}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _policy():
    # These imports are pure data/planning modules. No torch/vLLM/native import.
    from fluxmoe import paper_policy
    from fluxmoe.hybrid_capacity import rank_weights
    from fluxmoe.hybrid_contract import rank_spec
    need(paper_policy.RAW == RAW, 'frozen projection geometry differs')
    return paper_policy, rank_weights, rank_spec


def _source(source_identity):
    need(source_identity == SOURCE, 'only the frozen candidate source is permitted')
    _policy()


# vLLM-O：末若干层整层放 CPU，其余层 BF16 常驻，键为臂名、值为第一个 CPU 层。A40 上论文的 12.5%（末 4 层）在 90% 显存预算内
# 放不下（见 exps.md H36、H39）：主对照 O 放末 13 层，GPU KV 与 FluxMoE 最接近；O7 放末 7 层，是放得下的最少层数
O_FIRST_CPU_LAYER = {'O': 19, 'O7': 25}


def cpu_key(arm, rank, layer, expert, projection):
    need(arm in ('A', 'B', *O_FIRST_CPU_LAYER), 'unknown static placement arm')
    need(type(rank) is int and rank in range(4), 'invalid global rank')
    need(type(layer) is int and layer in range((rank // 2) * 16, (rank // 2 + 1) * 16),
         'global layer is outside rank PP ownership')
    need(type(expert) is int and expert in range(4) and projection in RAW,
         'invalid expert or projection')
    if arm == 'A':
        return layer >= 28
    if arm in O_FIRST_CPU_LAYER:
        return layer >= O_FIRST_CPU_LAYER[arm]
    # B：每层一张卡放 expert 0 的 gate_up、另一张放 expert 0 的 down，按层交替，两张卡的 CPU 字节相同（论文 §6.1、§4.2）
    return expert == 0 and projection == ('gate_up' if (rank + layer) % 2 == 0 else 'down')


def expected(rank, arm):
    """One warmed full rank forward; first-ever WAR counts are separate.

    begin_iteration retains the preceding forward's _last_read events. Only
    initial construction has empty last_read slots; warmup restores full WAR
    counts for the first two layers as well as the subsequent fourteen.
    """
    layers = range((rank // 2) * 16, (rank // 2 + 1) * 16)
    layer_rows = []
    for local, layer in enumerate(layers):
        groups = []
        for projection in RAW:  # Original gate_up -> down submission order.
            for backend in ('compressed', 'cpu'):
                experts = [e for e in range(4)
                           if cpu_key(arm, rank, layer, e, projection) == (backend == 'cpu')]
                if experts:
                    groups.append(dict(projection=projection, backend=backend,
                                       local_experts=experts,
                                       output_bytes=sum(RAW[projection] for _ in experts)))
        layer_rows.append(dict(global_layer=layer, local_layer=local,
                               backend_groups=groups, RAW_waits=len(groups),
                               WAR_waits=len(groups),
                               WAR_waits_first_forward=len(groups) if local >= 2 else 0))
    cpu = [(row['global_layer'], e, p) for row in layer_rows
           for p in RAW for e in range(4) if cpu_key(arm, rank, row['global_layer'], e, p)]
    return dict(global_rank=rank, arm=arm, forwards=1, projection_tensors=128,
                cpu_keys=[f'{l}:{e}:{p}' for l, e, p in cpu],
                cpu_tensors=len(cpu), compressed_tensors=128-len(cpu),
                h2d_copies=len(cpu), decode_launches=128-len(cpu),
                h2d_bytes=sum(RAW[p] for _, _, p in cpu),
                RAW_waits=sum(r['RAW_waits'] for r in layer_rows),
                WAR_waits=sum(r['WAR_waits'] for r in layer_rows),
                WAR_waits_first_forward=sum(r['WAR_waits_first_forward'] for r in layer_rows),
                layers=layer_rows,
                scope='per warmed completed rank forward; preceding last_read events retained; first-ever WAR separately recorded; not an independent sample')


def _rows(rows, exact):
    need(isinstance(rows, list) and len(rows) == 512, 'exactly 512 projection rows required')
    seen = set()
    for row in rows:
        r, l, e, p = (row[k] for k in ('global_rank', 'global_layer', 'local_expert', 'projection'))
        cpu_key('A', r, l, e, p)  # Topology and type checks, independent of selection.
        key = (r, l, e, p)
        need(key not in seen, 'duplicate projection row')
        seen.add(key)
        need(row['raw_bytes'] == RAW[p], 'invalid exact source byte accounting')
        if exact:
            need(row['exact'] is True and row['global_expert'] == r % 2 * 4 + e,
                 'exact source/global expert identity differs')
            need(type(row['nodes']) is int and 1 <= row['nodes'] <= 512
                 and type(row['container_bytes']) is int and row['container_bytes'] > 288,
                 'invalid native container metadata')
            need(all(isinstance(row[k], str) and re.fullmatch('[0-9a-f]{64}', row[k])
                     for k in ('raw_sha256', 'container_sha256')), 'source hash identity missing')
            need(isinstance(row['filename'], str) and Path(row['filename']).is_absolute(),
                 'cache entry must retain absolute original target path')
    wanted = {(r, l, e, p) for r in range(4)
              for l in range((r // 2) * 16, (r // 2 + 1) * 16)
              for e in range(4) for p in RAW}
    need(seen == wanted, 'full TP2/PP2/EP2 source coverage differs')


def _compute(rows, arm, *, exact, manifest_sha, source_identity, gpu_total_bytes,
             kv_bytes, runtime_reserve_bytes):
    _source(source_identity)
    need(type(gpu_total_bytes) is int and gpu_total_bytes == GPU_TOTAL,
         'frozen physical GPU total differs; target free-memory gate remains required')
    need(kv_bytes == KV_BYTES and runtime_reserve_bytes == RUNTIME_RESERVE_BYTES,
         'fixed KV/runtime reserve differs')
    _rows(rows, exact)
    policy, rank_weights, rank_spec = _policy()
    ranks = {}
    for rank in range(4):
        specs = {policy.TensorKey(row['global_layer'], row['local_expert'], row['projection']):
                 policy.TensorSpec(policy.TensorKey(row['global_layer'], row['local_expert'], row['projection']),
                                   row['raw_bytes'], policy.native_bytes(row['container_bytes'], row['raw_bytes'] // 2))
                 for row in rows if row['global_rank'] == rank}
        cpu = {key for key in specs if cpu_key(arm, rank, key.layer, key.expert, key.projection)}
        budget = policy.Budget(int(gpu_total_bytes * .9), rank_weights(rank)['dense_BF16_bytes'],
                               kv_bytes, runtime_reserve_bytes, cpu_cap=CPU_CAP_BYTES)
        state = policy.ResidencyState(specs.values(), cpu_keys=cpu, cpu_budget_bytes=CPU_CAP_BYTES)
        account = budget.account(specs, state.backends)
        need(account['fits'], 'static arm exceeds exact per-rank GPU/CPU budget')
        work = expected(rank, arm)
        need(account['pinned_CPU_bytes'] == work['h2d_bytes'], 'CPU placement/expected bytes differ')
        plan = dict(**policy.encode_state(state), resident_layers=[], budget=account,
                    per_layer=[dict(global_layer=l, resident=False,
                                    CPU_keys=[policy.key_text(k) for k in sorted(cpu) if k.layer == l],
                                    reason='frozen static placement; no bandwidth adaptation or migration')
                               for l in rank_spec(rank)['layers']])
        ranks[str(rank)] = dict(rank_spec=rank_spec(rank), budget_parameters=asdict(budget),
                                plan=plan, expected_per_forward=work)
    actual_cpu = sum(r['plan']['budget']['pinned_CPU_bytes'] for r in ranks.values())
    need(actual_cpu == GLOBAL_CPU_BYTES, 'global actual CPU volume must equal 12.5 percent')
    need(sum(r['expected_per_forward']['decode_launches'] for r in ranks.values()) == 448
         and sum(r['expected_per_forward']['h2d_copies'] for r in ranks.values()) == 64,
         'global physical materialization extent differs')
    return dict(protocol='paper-mixed-v1' if exact else 'static-placement-size-ledger-preview-v1',
                revision=REVISION, source_id=SOURCE, exact_sources=exact, ranks=ranks,
                cache_manifest_sha256=manifest_sha, bandwidth_profile_sha256=None,
                controlled_correctness_only=True, formal_performance_allowed=False,
                scope='fixed batch3, TP2/PP2/EP2, KV17MiB, no resident layers, no actuation or capacity claim',
                initial_bandwidth_rule='not applied; frozen equal-global-byte placement comparison',
                static_placement=dict(schema=SCHEMA, arm=arm,
                    policy='H_last_four_global_layers_CPU' if arm == 'A' else 'distributed_one_gate_up_and_one_down_per_layer',
                    cache_manifest_verified=exact, execution_allowed=exact,
                    global_projection_tensors=512, global_cpu_projection_tensors=64,
                    global_expert_raw_bytes=84 * 2**30, global_actual_cpu_bytes=actual_cpu,
                    global_actual_cpu_fraction=.125, common_per_rank_cpu_cap_bytes=CPU_CAP_BYTES,
                    sum_per_rank_caps_bytes=4 * CPU_CAP_BYTES,
                    cap_sum_is_actual_usage=False, version=0, residents=[], migrations=0,
                    fixed_environment=dict(ENVIRONMENT), global_h2d_bytes_per_forward=actual_cpu,
                    global_decode_launches_per_forward=448, global_h2d_copies_per_forward=64,
                    original_projection_order=['gate_up', 'down'], stream_priority=0,
                    fixed_topology=dict(TP=2, PP=2, EP=2, DP=1, world_size=4),
                    resource_scope='accounting only; current server resource gates and allocation evidence still mandatory'))


def build_from_file(cache_manifest_path, arm, *, source_identity=SOURCE,
                    gpu_total_bytes=GPU_TOTAL, kv_bytes=KV_BYTES,
                    runtime_reserve_bytes=RUNTIME_RESERVE_BYTES):
    """Target-only exact-cache binding; no payload re-encoding or GPU work."""
    need(isinstance(cache_manifest_path, (str, Path)), 'a real manifest path is required')
    path = Path(cache_manifest_path)
    data = path.read_bytes()
    need(hashlib.sha256(data).hexdigest() == CACHE_SHA, 'frozen cache manifest SHA256 differs')
    cache = json.loads(data)
    need(cache['status'] == 'CPU_full512_prepared' and cache['revision'] == REVISION,
         'exact prepared cache revision/status differs')
    return _compute(cache['tensors'], arm, exact=True, manifest_sha=CACHE_SHA,
                    source_identity=source_identity, gpu_total_bytes=gpu_total_bytes,
                    kv_bytes=kv_bytes, runtime_reserve_bytes=runtime_reserve_bytes)


def build(cache_manifest_path, arm, **kwargs):
    return build_from_file(cache_manifest_path, arm, **kwargs)


def preview_from_size_ledger(rows, arm, *, source_identity=SOURCE):
    """Local arithmetic replay ONLY. This result cannot pass the exact loader."""
    return _compute(rows, arm, exact=False, manifest_sha=None,
                    source_identity=source_identity, gpu_total_bytes=GPU_TOTAL,
                    kv_bytes=KV_BYTES, runtime_reserve_bytes=RUNTIME_RESERVE_BYTES)


def validate_bundle(bundle, cache_manifest_path, arm):
    need(bundle == build_from_file(cache_manifest_path, arm), 'full frozen static plan differs')
    return True
