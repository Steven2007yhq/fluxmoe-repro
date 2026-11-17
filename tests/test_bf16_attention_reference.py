"""Small CPU arithmetic tests; these are not performance or model evidence."""
from types import SimpleNamespace as NS
import unittest
import torch
from fluxmoe.bf16_attention_reference import history_attention,launch_plan

class ReferenceTests(unittest.TestCase):
    def test_one_tile_matches_explicit_unnormalized_bf16_probability(self):
        q=torch.tensor([[1.,2.,3.,4.]],dtype=torch.bfloat16)
        k=torch.tensor([[[.1,.2,.3,.4]],[[.5,.6,.7,.8]],[[.2,.3,.8,.1]]],dtype=torch.bfloat16)
        v=torch.tensor([[[100.,-30.,40.,-70.]],[[20.,10.,-20.,35.]],[[.5,-1.,6.,9.]]],dtype=torch.bfloat16)
        logits=(q.float()*k[:,0].float()).sum(-1)*.5
        p=(logits-logits.max()).exp()
        expected=((p.to(torch.bfloat16).float()[:,None]*v[:,0].float()).sum(0)/p.sum()).to(torch.bfloat16)
        actual=history_attention(q,torch.cat((k,v),-1),scale=.5,tile_size=32,num_segments=1)
        self.assertTrue(torch.equal(actual[0],expected))

    def test_segment_reduction_preserves_constant_values_and_GQA(self):
        generator=torch.Generator().manual_seed(40)
        q=torch.randn(4,8,generator=generator).bfloat16()
        k=torch.randn(65,2,8,generator=generator).bfloat16()
        v=torch.full_like(k,3.5)
        for segments in [1,2,16]:
            actual=history_attention(q,torch.cat((k,v),-1),scale=.3535533905932738,tile_size=16,num_segments=segments)
            self.assertTrue(torch.allclose(actual,torch.full_like(q,3.5),atol=.03125,rtol=0))

    def test_launch_metadata_selects_prefill_or_segmented_decode(self):
        metadata=NS(seq_threshold_3D=16,num_par_softmax_segments=16,max_query_len=1,
            seq_lens=[12,48],softmax_segm_output=object(),softmax_segm_max=object(),softmax_segm_expsum=object())
        self.assertEqual(launch_plan(metadata),dict(tile_size=16,num_segments=16))
        metadata.max_query_len=128
        self.assertEqual(launch_plan(metadata),dict(tile_size=32,num_segments=1))
        with self.assertRaises(ValueError):launch_plan(metadata,use_td=True)

    def test_wrong_history_values_are_not_an_equivalent_reference(self):
        generator=torch.Generator().manual_seed(50)
        q=torch.randn(4,8,generator=generator).bfloat16()
        history=torch.randn(20,2,16,generator=generator).bfloat16()
        expected=history_attention(q,history,scale=.35,tile_size=16,num_segments=16)
        history[:,:,8:]+=4
        wrong=history_attention(q,history,scale=.35,tile_size=16,num_segments=16)
        self.assertFalse(torch.allclose(wrong,expected,atol=1e-3,rtol=1e-2))

if __name__=='__main__':unittest.main()
