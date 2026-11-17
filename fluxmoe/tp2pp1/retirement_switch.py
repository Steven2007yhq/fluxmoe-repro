"""Instance-bound exact two-line intervention; no event/pager/native changes."""
import hashlib
import inspect
import textwrap
import types
from fluxmoe.tp2pp1.prefetch_common import BASE, need, read, sha, check_u0

def digest(text): return hashlib.sha256(text.encode()).hexdigest()

def functions(cls):
    contract=read(BASE/'retirement-methods.json')
    need(sha(inspect.getsourcefile(cls))==contract['planner_sha256'],'frozen planner source differs')
    a=(BASE/'retirement-origin/collect-A.py.txt').read_text()
    b=(BASE/'retirement-origin/collect-B.py.txt').read_text()
    need(digest(a)==contract['methods']['A'] and digest(b)==contract['methods']['B'],'method body changed')
    need(b.replace('    if not self._retired:\n        return\n','',1)==a,'not the exact two-line intervention')
    need(textwrap.dedent(inspect.getsource(cls._collect))==a,'live class method differs')
    namespace=dict(cls._collect.__globals__)
    exec(compile(b,str(BASE/'retirement-origin/collect-B.py.txt'),'exec'),namespace)
    return {'A':cls._collect,'B':namespace['_collect']}

class CountValues(dict):
    def __init__(self): super().__init__(); self.visited=0; self.calls=0
    def values(self):
        self.visited+=len(self);self.calls+=1
        return super().values()

def probe(cls, fn):
    # Isolated metadata only, outside all model/capture windows; real pager untouched.
    from fluxmoe.planner import TensorKey
    key=TensorKey(0,0,'down');m=cls({key:'compressed'});m._collect=types.MethodType(fn,m)
    m._readers=CountValues();tokens=[m.begin_read(m.snapshot(),key) for _ in range(128)]
    for token in tokens:m.complete_read(token)
    need(m.snapshot().version==0 and not m._readers and not m._retired and not m._ready
         and not m.has_pending and m._next_reader==128,'probe changed lifetime semantics')
    return dict(readers=128,reader_entries_visited=m._readers.visited,values_calls=m._readers.calls,
                isolated=True,timed_model_counter=False,final_state='version0_no_readers_retired_ready_pending')

class RetirementSwitch:
    def __init__(self,metadata):
        from fluxmoe.planner import VersionedBackends
        need(type(metadata) is VersionedBackends and '_collect' not in vars(metadata),'unexpected metadata method override')
        self.metadata=metadata;self.functions=functions(VersionedBackends);self.arm=None
    def verify(self,arm):
        need(arm in self.functions and self.arm==arm,'wrong retirement arm')
        bound=self.metadata._collect
        need(bound.__self__ is self.metadata and bound.__func__ is self.functions[arm],'actual method binding differs')
    def receipt(self,arm):
        self.verify(arm)
        p=probe(type(self.metadata),self.metadata._collect.__func__)
        row=dict(arm=arm,method_sha256=read(BASE/'retirement-methods.json')['methods'][arm],
                 instance_method_verified=True,probe=p,metadata_version=self.metadata.snapshot().version,
                 outstanding_metadata_readers=len(self.metadata._readers),retired=len(self.metadata._retired),
                 has_pending=self.metadata.has_pending)
        validate_receipt(row,arm);return row
    def select(self,pager,arm,fence):
        need(arm in self.functions,'unknown arm')
        need(fence['all_local_streams_completed'] and fence['PP_send_handles_remaining']==0,'completed device/PP fence required')
        need(not pager._active and pager._acquired is None,'switch during forward')
        need(pager.state.metadata is self.metadata and pager.prefetch_enabled is True,'pager or prefetch differs')
        check_u0(pager)
        need(not self.metadata._retired,'U0 unexpectedly has retired copies')
        self.metadata._collect=types.MethodType(self.functions[arm],self.metadata);self.arm=arm
        return self.receipt(arm)

def validate_receipt(row,arm):
    contract=read(BASE/'retirement-methods.json');p=row['probe']
    need(row['arm']==arm and row['method_sha256']==contract['methods'][arm]
         and row['instance_method_verified'] is True,'method receipt differs')
    need(p==dict(readers=128,reader_entries_visited=contract['probe_expected'][arm],
         values_calls=128 if arm=='A' else 0,isolated=True,timed_model_counter=False,
         final_state='version0_no_readers_retired_ready_pending'),'scan probe differs')
    need(row['metadata_version']==0 and row['retired']==0 and row['has_pending'] is False,'non-U0 metadata')

def audit_receipts(run,case):
    from pathlib import Path
    workers={r['global_rank']:r['pid'] for r in run['initial_workers']}
    groups=[('B',run['qualification_switch'],'method')]
    for segment,r in enumerate(run['segments']):
        arm='ABBA'[segment]
        for key in ('switch','begin','end'):groups.append((arm,r[key],'method'))
        for rank,pid in workers.items():
            row=read(Path(case)/'observations'/f'rank{rank}-segment{segment}.json')
            need(row['pid']==pid and row['prefetch_enabled'] is True,'observation prefetch/PID differs')
            validate_receipt(row['method'],arm)
    for arm,rows,key in groups:
        need(len(rows)==4 and {r['global_rank']:r['pid'] for r in rows}==workers,'method receipt rank/PID coverage differs')
        for row in rows:
            need(row['prefetch_enabled'] is True,'prefetch changed between arms')
            validate_receipt(row[key],arm)
