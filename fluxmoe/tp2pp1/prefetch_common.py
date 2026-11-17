"""New diagnostic contract. Imports are CPU-only; old entry points are not used."""
import hashlib
import json
import os
from pathlib import Path
import time

BASE = Path(__file__).resolve().parent
PHASES = ['cpu-preflight', 'paged', 'audit']

def need(value, message):
    if not value:
        raise ValueError(message)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def save(path, value):
    with Path(path).open('x') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n'); file.flush(); os.fsync(file.fileno())

def publish(path, value):
    """Exclusive, complete receipt visibility for the ownership handshake."""
    path = Path(path); tmp = path.with_name(path.name + '.writing')
    save(tmp, value)
    os.link(tmp, path)  # no replacement; incomplete .writing file remains evidence

def protocol():
    return read(BASE / 'PREFETCH_PROTOCOL.json')

def proc(pid):
    try:
        path = Path('/proc') / str(pid)
        fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=int(pid), state=fields[0], ppid=int(fields[1]), pgid=int(fields[2]),
                    sid=int(fields[3]), start_ticks=int(fields[19]),
                    argv=[x.decode() for x in (path/'cmdline').read_bytes().split(b'\0') if x])
    except (FileNotFoundError, ProcessLookupError):
        return None

def same_process(identity):
    current = proc(identity['pid'])
    return current is not None and all(current[k] == identity[k] for k in ('pid','start_ticks','pgid','sid','argv'))

def group_members(group):
    rows = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        row = proc(int(path.name))
        if row and row['pgid'] == group and row['state'] != 'Z':
            need(row['sid'] == group, 'owned group session differs')
            rows.append(row)
    return rows

def register_frontend(case):
    """Nsight-created SID is accepted only by our live, identity-pinned wrapper."""
    case = Path(case); owner = read(case/'profile-owner.json')
    need(owner['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'boot changed')
    need(same_process(owner['process']), 'profile owner identity changed')
    identity = proc(os.getpid())
    need(identity['pid'] == identity['pgid'] == identity['sid'], 'frontend must own dedicated SID/PGID')
    publish(case/'frontend-registration.json', dict(process=identity, nonce=owner['nonce'],
        boot_id=owner['boot_id'], entry_sha256=sha(BASE/'engine/prefetch_entry.py')))
    deadline = time.monotonic() + 30
    while not (case/'frontend-accepted.json').exists():
        need(same_process(owner['process']) and time.monotonic() < deadline, 'ownership handshake timed out')
        time.sleep(.05)
    accepted = read(case/'frontend-accepted.json')
    need(accepted['process'] == identity and accepted['nonce'] == owner['nonce'], 'ownership acceptance differs')
    return accepted

def validate_registration(owner, receipt, expected_argv):
    row = receipt['process']
    need(receipt['nonce'] == owner['nonce'] and receipt['boot_id'] == owner['boot_id'], 'foreign registration')
    need(receipt['entry_sha256'] == sha(BASE/'engine/prefetch_entry.py'), 'frontend source changed')
    need(row['pid'] == row['pgid'] == row['sid'] and row['argv'] == expected_argv, 'frontend command/group differs')
    need(same_process(row) and same_process(owner['process']), 'ownership PID reused or process exited')
    chain = []; cursor = proc(row['ppid'])
    for _ in range(8):
        need(cursor is not None, 'broken frontend ancestry')
        chain.append(cursor)
        if cursor['pid'] == owner['process']['pid']:
            break
        cursor = proc(cursor['ppid'])
    need(chain[-1]['pid'] == owner['process']['pid'], 'frontend is outside profiler owner ancestry')
    return dict(receipt, ancestry=chain, accepted_monotonic_ns=time.perf_counter_ns())

def expected_permit():
    return dict(scope='U0_PROJECTION_ORDER_ONE_ENGINE_NINE_BATCHES_ABBA', approved=True,
        max_engine_groups=1, max_batches=9, automatic_retries=0,
        protocol_sha256=sha(BASE/'PREFETCH_PROTOCOL.json'),
        delivery_manifest_sha256=sha(BASE/'delivery_manifest.json'),
        new_bounded_CPU_checks_required=True, formal_performance_allowed=False)

def verify_permit(path):
    value = read(path)
    need(value == expected_permit(), 'exact new diagnostic scope or source authorization differs')
    return value

def check_u0(pager):
    need(not pager.residents and pager.state.snapshot().version == 0, 'U0 layout/version changed')
    need(not pager.prepared and not pager.pending_decision and not pager.state.metadata.has_pending,
         'pending backend migration invalidates single-factor comparison')
    need(all(v == 'compressed' for v in pager.state.backends.values()), 'backend changed')
    need(pager._counters['h2d_copies'] == 0 and pager.live_budget()['fits'], 'H2D or live budget violation')
    need(not any(r.get('event') == 'publish' for r in pager.history), 'backend publication occurred')

def switch(pager, enabled, fence):
    need(type(enabled) is bool, 'prefetch switch must be boolean')
    need(fence['all_local_streams_completed'] and fence['PP_send_handles_remaining'] == 0,
         'switch requires completed device and PP fence')
    need(not pager._active and pager._acquired is None, 'switch inside active forward')
    check_u0(pager)
    pager.prefetch_enabled = enabled

def intervals_union(rows):
    total = 0; end = None
    for a,b in sorted(rows):
        need(b >= a, 'negative interval')
        if end is None or a > end:
            total += b-a; end=b
        elif b > end:
            total += b-end; end=b
    return total

def direction(samples):
    need(len(samples) == 4 and [r['arm'] for r in samples] == list('ABBA'), 'ABBA extent differs')
    a = [r['elapsed_ns'] for r in samples if r['arm']=='A']
    b = [r['elapsed_ns'] for r in samples if r['arm']=='B']
    need(all(type(v) is int and v > 0 for v in a+b), 'invalid completed window time')
    return 'A_faster_descriptive_only' if max(a)<min(b) else (
        'B_faster_descriptive_only' if max(b)<min(a) else 'inconclusive')
