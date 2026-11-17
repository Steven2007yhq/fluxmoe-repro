"""Bounded CPU-only attention/cache fixtures, never model/GPU evidence."""
from copy import deepcopy
from types import SimpleNamespace as NS, ModuleType
from unittest.mock import patch
import math
import unittest

import torch
import torch.nn.functional as F

from fluxmoe.pp4_kv_checks import KVHistoryObserver, audit_pp4_kv
from fluxmoe.bf16_attention_reference import REFERENCE


def evidence_fixture():
    workers=[];rows=[]
    for rank in range(4):
        workers.append(dict(loading=dict(topology=dict(pp_rank=rank)),kv_cache=dict(
            tensor_bytes=16*2**20,num_blocks=32,tensors=[dict(shape=[32,8,16,256],data_ptr=rank+1)])))
        values=[]
        for layer in range(rank*8,(rank+1)*8):
            values.append(dict(global_layer=layer,history_oracle='retained original BF16 K/V inputs, not the cache being tested',
                attention_reference=REFERENCE,
                prefill_forwards=1,decode_forwards=1,chunked_prefill_forwards=1,rewritten_slots=1,
                cache_write_checks=10,history_read_checks=1,history_value_checks=10,
                cache_write_failures=0,history_read_failures=0,history_missing_slots=0,history_value_failures=0,
                nonfinite_attention_checks=0,max_attention_abs_error=0.001,
                steps=[dict(query_lens=[1],seq_lens=[10],written_slots=[9])]))
        rows.append(dict(pp_rank=rank,layers=values))
    return rows,workers


class FakeAttention(torch.nn.Module):
    def __init__(self, context):
        super().__init__()
        self.context=context
        self.num_heads=4;self.num_kv_heads=2;self.head_size=self.head_size_v=4
        self.layer_name='model.layers.0.self_attn.attn'
        self.impl=type('TritonAttentionImpl',(),{})()
        self.impl.alibi_slopes=None;self.impl.sliding_window=(-1,-1)
        self.impl.logits_soft_cap=0;self.impl.scale=0.5
        self.kv_cache=torch.full((4,2,4,8),float('nan'),dtype=torch.bfloat16)
        self.corrupt_write=False

    def forward(self,query,key,value):
        metadata=self.context.attn_metadata[self.layer_name]
        starts=metadata.query_start_loc.tolist();lengths=metadata.seq_lens.tolist()
        slots=self.context.slot_mapping[self.layer_name].tolist()
        for index,slot in enumerate(slots):
            block,offset=divmod(slot,4)
            self.kv_cache[block,:,offset,:]=torch.cat((key[index],value[index]),dim=-1)
        if self.corrupt_write:
            block,offset=divmod(slots[0],4);self.kv_cache[block,:,offset,0]+=1
        out=torch.zeros_like(query)
        for request,(begin,end) in enumerate(zip(starts,starts[1:])):
            seq=lengths[request];table=metadata.block_table[request].tolist()
            for index in range(begin,end):
                upto=seq-(end-begin)+(index-begin)+1
                history=torch.stack([self.kv_cache[table[p//4],:,p%4,:] for p in range(upto)]).float()
                k,v=history.split(4,dim=-1)
                k=k.transpose(0,1).repeat_interleave(2,dim=0)[None]
                v=v.transpose(0,1).repeat_interleave(2,dim=0)[None]
                q=query[index].float()[None,:,None,:]
                out[index]=F.scaled_dot_product_attention(q,k,v,is_causal=False,scale=.5)[0,:,0,:]
        return out


class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.context=NS(attn_metadata={},slot_mapping={})
        module=ModuleType('vllm.forward_context')
        module.get_forward_context=lambda:self.context
        self.patcher=patch.dict('sys.modules',{'vllm.forward_context':module})
        self.patcher.start();self.addCleanup(self.patcher.stop)
        self.layer=FakeAttention(self.context)
        self.observer=KVHistoryObserver(self.layer)
        self.addCleanup(self.observer.remove)

    def step(self,slots,length,table=(0,)):
        count=len(slots)
        metadata=NS(causal=True,num_actual_tokens=count,query_start_loc=torch.tensor([0,count]),
                    seq_lens=torch.tensor([length]),block_table=torch.tensor([table]),
                    max_query_len=count,seq_threshold_3D=None,num_par_softmax_segments=None,
                    softmax_segm_output=None,softmax_segm_max=None,softmax_segm_expsum=None)
        self.context.attn_metadata={self.layer.layer_name:metadata}
        self.context.slot_mapping={self.layer.layer_name:torch.tensor(slots)}
        gen=torch.Generator().manual_seed(100+length)
        q=torch.randn(count,4,4,generator=gen,dtype=torch.float32).to(torch.bfloat16)
        k=torch.randn(count,2,4,generator=gen,dtype=torch.float32).to(torch.bfloat16)
        v=torch.randn(count,2,4,generator=gen,dtype=torch.float32).to(torch.bfloat16)
        return self.layer(q,k,v)

    def test_correct_writes_history_and_slot_reuse(self):
        self.step([0,1],2)
        self.step([2],3)
        self.step([0,1],2)  # Fresh logical request reuses released slots.
        self.step([2],3)
        data=self.observer.data
        self.assertEqual(data['cache_write_failures'],0)
        self.assertEqual(data['history_read_failures'],0)
        self.assertEqual(data['history_value_failures'],0)
        self.assertEqual(data['history_value_checks'],6)
        self.assertGreater(data['rewritten_slots'],0)
        self.assertEqual(len(self.observer.expected_slots),3)
        self.assertTrue(torch.isnan(self.layer.kv_cache[3]).all())

    def test_stale_cache_corruption_detected_by_original_input_oracle(self):
        self.step([0,1],2)
        self.layer.kv_cache[0,:,0,4:]+=2
        self.step([2],3)
        self.assertEqual(self.observer.data['cache_write_failures'],0)
        self.assertGreater(self.observer.data['history_value_failures'],0)
        self.assertGreater(self.observer.data['history_read_failures'],0)

    def test_current_cache_write_corruption_detected(self):
        self.layer.corrupt_write=True
        self.step([0,1],2)
        self.assertGreater(self.observer.data['cache_write_failures'],0)

    def test_duplicate_actual_slots_rejected_before_attention(self):
        with self.assertRaisesRegex(ValueError,'alias'):
            self.step([0,0],2)
        self.assertTrue(torch.isnan(self.layer.kv_cache).all())

    def test_missing_history_is_failure_without_uninitialized_read(self):
        self.step([2],3)
        self.assertEqual(self.observer.data['history_missing_slots'],2)
        self.assertEqual(self.observer.data['history_value_checks'],0)
        self.assertEqual(self.observer.data['history_read_failures'],1)


class EvidenceTests(unittest.TestCase):
    def test_complete_all32_layer_fixture_and_lifetime_check(self):
        rows,workers=evidence_fixture()
        self.assertEqual(audit_pp4_kv(rows,workers,deepcopy(workers))['status'],'passed')
        changed=deepcopy(workers);changed[2]['kv_cache']['tensors'][0]['data_ptr']=99
        self.assertEqual(audit_pp4_kv(rows,workers,changed)['status'],'failed')

    def test_missing_layer_failure_count_and_absent_oracle_rejected(self):
        for kind in ('missing','corruption','oracle','reuse','history'):
            rows,workers=evidence_fixture()
            if kind=='missing':rows[1]['layers'].pop()
            if kind=='corruption':rows[1]['layers'][0]['history_value_failures']=1
            if kind=='oracle':rows[1]['layers'][0].pop('history_oracle')
            if kind=='reuse':rows[1]['layers'][0]['rewritten_slots']=0
            if kind=='history':rows[1]['layers'][0]['history_read_checks']=0
            with self.subTest(kind=kind):
                self.assertEqual(audit_pp4_kv(rows,workers,workers)['status'],'failed')


if __name__=='__main__':
    unittest.main(verbosity=2)
