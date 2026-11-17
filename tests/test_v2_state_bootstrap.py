"""CPU transport/ordering fixtures; never reported as target GPU validation."""
from types import SimpleNamespace as NS,ModuleType
from unittest.mock import patch
import unittest
import torch
from fluxmoe.v2_state_bootstrap import prewarm_v2_state_kernels

class BootstrapTests(unittest.TestCase):
    def fixture(self,bad=False):
        events=[]
        class State:
            def __init__(self,**kwargs):
                events.append(('geometry',kwargs));self.req_id_to_index={}
                self.all_token_ids=NS(gpu=torch.zeros(3,512,dtype=torch.int32))
                self.total_len=NS(gpu=torch.zeros(3,dtype=torch.int32))
                self.num_computed_tokens=NS(gpu=torch.zeros(3,dtype=torch.int32))
            def add_request(self,key,**kwargs):self.req_id_to_index[key]=2;events.append('staged')
            def apply_staged_writes(self):
                self.all_token_ids.gpu[2,:2]=torch.tensor([1,99 if bad else 2]);self.total_len.gpu[2]=2;events.append('applied')
        m=ModuleType('vllm.v1.worker.gpu.states');m.RequestState=State
        d=ModuleType('vllm.distributed');d.get_pp_group=lambda:NS(cpu_group='owned-fixture-cpu-group')
        config=NS(scheduler_config=NS(max_num_seqs=3,max_num_batched_tokens=128),model_config=NS(max_model_len=512,get_vocab_size=lambda:32000))
        return events,m,d,config
    def test_fences_and_barrier_after_owned_write_validation(self):
        events,m,d,config=self.fixture()
        with patch.dict('sys.modules',{'vllm.distributed':d,'vllm.v1.worker.gpu.states':m}),patch('torch.cuda.synchronize',side_effect=lambda device:events.append('fenced')),patch('torch.distributed.barrier',side_effect=lambda group:events.append(('barrier',group))):
            result=prewarm_v2_state_kernels(config,torch.device('cpu'))
        self.assertFalse(result['real_runner_state_mutated'])
        self.assertEqual(events[-4:],['applied','fenced','fenced',('barrier','owned-fixture-cpu-group')])
    def test_corrupt_bootstrap_never_reaches_barrier(self):
        events,m,d,config=self.fixture(bad=True)
        with patch.dict('sys.modules',{'vllm.distributed':d,'vllm.v1.worker.gpu.states':m}),patch('torch.cuda.synchronize'),patch('torch.distributed.barrier')as barrier:
            with self.assertRaisesRegex(RuntimeError,'differ'):prewarm_v2_state_kernels(config,torch.device('cpu'))
            barrier.assert_not_called()

if __name__=='__main__':unittest.main()
