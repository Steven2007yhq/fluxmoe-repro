import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from fluxmoe.pp4_validation import compare,workload,source_id,engine_config,request_replay_check
from tests.test_pp4_kv import evidence_fixture
from fluxmoe.pp4_batch import BATCH_PROTOCOL

@unittest.skipUnless(importlib.util.find_spec('numpy'),'numpy required for logit comparison')
class PP4AuditTests(unittest.TestCase):
    def test_explicit_KV_budget_includes_reserved_null_block(self):
        config=engine_config()
        # Independent fixed Mixtral/PP4 geometry:8layers,8KVheads,128head_dim,
        # K+V, BF16 and16tokens/block. vLLM permanently reserves one block.
        bytes_per_block=8*8*128*2*2*config['block_size']
        usable_tokens=(config['kv_cache_memory_bytes']//bytes_per_block-1)*config['block_size']
        self.assertGreaterEqual(usable_tokens,config['max_model_len'])
        self.assertEqual((16*2**20//bytes_per_block-1)*16,496)

    def fixture(self,directory,alter=False):
        import numpy as np
        root=Path(directory)
        for mode in ('resident','paged'):
            folder=root/mode;folder.mkdir()
            a=np.arange(32000,dtype=np.float32)[None,:]/10000
            if alter and mode=='paged':a[0,100]+=0.1
            path=folder/'logits.pp3.npz';np.savez(path,call_00000=a)
            workers=[]
            for rank in range(4):
                mapping=[dict(global_layer=i,pager_local_layer=i-rank*8,pp_rank=rank) for i in range(rank*8,(rank+1)*8)]
                weights=[dict(layer=i,pp_rank=rank,w13_sha256=str(i),w2_sha256=str(i)) for i in range(rank*8,(rank+1)*8)]
                workers.append(dict(loading=dict(checkpoint_experts_bitwise_verified=True,topology=dict(pp_rank=rank),mapping=mapping,expert_weights=weights),
                    forward_counts=dict(started=2,completed=2),pager_counters=dict(decode_launches=2,h2d_copies=2),
                    pager_memory=dict(preparation_backend='native',stream_priorities={'load':0})))
            kv,allocations=evidence_fixture()
            samples=[]
            for rank in range(4):
                arrays={}
                for layer in range(rank*8,(rank+1)*8):
                    prefix=f'L{layer}_first_'
                    arrays.update({prefix+'query':np.array([[0]],dtype=np.uint16),
                        prefix+'history':np.array([[[0,0x3f80]]]*3,dtype=np.uint16),
                        prefix+'actual':np.ones((1,1),dtype=np.float32),
                        prefix+'reference':np.ones((1,1),dtype=np.float32),
                        prefix+'fp32_sdpa':np.ones((1,1),dtype=np.float32),
                        prefix+'scale':np.asarray(1.),prefix+'tile_size':np.asarray(32),prefix+'num_segments':np.asarray(1)})
                sample_path=folder/f'kv-reference-rank{rank}.npz';np.savez(sample_path,**arrays)
                samples.append(dict(pp_rank=rank,filename=str(sample_path),sha256=hashlib.sha256(sample_path.read_bytes()).hexdigest()))
            for worker,allocation in zip(workers,allocations):worker['kv_cache']=allocation['kv_cache']
            requests=[dict(prompt_token_ids=[1,2],token_ids=[3]*8,finish_reason='length',stop_reason=None,finished=True,
                           logprobs=[-1.]*8,prompt_logprobs=[None,-1.]) for x in workload()]
            run=dict(status='completed',checkpoint={'id':'fixture'},source_id=source_id(),engine_config=engine_config(),workload=workload(),sampling={'fixture':True},hostname='fixture',process_environment={},
                     diagnostic_schema=4,batch_protocol=BATCH_PROTOCOL,instrumented_rounds=2,kv_evidence=kv,kv_reference_samples=samples,repeat_requests=requests,uninstrumented_requests=requests,
                     initial_workers=workers,final_workers=workers,teardown=[{'closed':True}]*4,requests=requests,
                     logits=[dict(active=True,pp_rank=3,filename=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())])
            (folder/'run.json').write_text(json.dumps(run))
    def test_complete_synthetic_evidence_audit_and_real_logit_difference_rejected(self):
        for alter in (False,True):
            with tempfile.TemporaryDirectory() as d:
                self.fixture(d,alter)
                if alter:
                    with self.assertRaises(RuntimeError):compare(Path(d),announce=False)
                else:compare(Path(d),announce=False)
                report=json.loads((Path(d)/'comparison.json').read_text())
                self.assertEqual(report['status'],'failed' if alter else 'passed')
                self.assertFalse(report['formal_performance_allowed'])
    def test_missing_worker_fails_even_identical_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            self.fixture(d)
            path=Path(d)/'paged/run.json';run=json.loads(path.read_text());run['final_workers'].pop();path.write_text(json.dumps(run))
            with self.assertRaises(RuntimeError):compare(Path(d),announce=False)
            report=json.loads((Path(d)/'comparison.json').read_text())
            self.assertIn('paged: missing workers',report['errors'])

    def test_uninstrumented_or_missing_probabilities_rejected(self):
        for kind in ('token','logprob'):
            with tempfile.TemporaryDirectory() as d:
                self.fixture(d)
                path=Path(d)/'paged/run.json';run=json.loads(path.read_text())
                if kind=='token':run['uninstrumented_requests'][0]['token_ids'][0]=100
                else:run['uninstrumented_requests'][0]['logprobs']=None
                path.write_text(json.dumps(run))
                with self.assertRaises(RuntimeError):compare(Path(d),announce=False)

    def test_raw_kv_history_failure_rejected_even_identical_logits(self):
        with tempfile.TemporaryDirectory() as d:
            self.fixture(d)
            path=Path(d)/'paged/run.json';run=json.loads(path.read_text())
            run['kv_evidence'][0]['layers'][0]['history_value_failures']=1
            path.write_text(json.dumps(run))
            with self.assertRaises(RuntimeError):compare(Path(d),announce=False)

    def test_reference_cpu_rounding_allowed_but_actual_corruption_rejected(self):
        import numpy as np
        from fluxmoe.pp4_reference_audit import audit_reference_samples
        for corrupt in (False,True):
            with tempfile.TemporaryDirectory()as d:
                self.fixture(d);folder=Path(d)/'paged'
                path=folder/'run.json';run=json.loads(path.read_text())
                row=run['kv_reference_samples'][0];sample=folder/Path(row['filename']).name
                with np.load(sample)as archive:arrays={k:archive[k].copy()for k in archive.files}
                arrays['L0_first_reference'][:]=1.0078125  # one BF16 ULP, within the existing numeric tolerance
                if corrupt:arrays['L0_first_actual'][:]=2.
                np.savez(sample,**arrays);row['sha256']=hashlib.sha256(sample.read_bytes()).hexdigest()
                check=audit_reference_samples(folder,run)
                self.assertEqual(check['status'],'failed'if corrupt else'passed')
                self.assertEqual(check['saved_reference_samples_not_bitwise_identical'],1)
                if corrupt:self.assertTrue(any('actual output' in e for e in check['errors']))

if __name__=='__main__':unittest.main()
