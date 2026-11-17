import os
import hashlib
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from fluxmoe.integrations.pp4 import stage_range,stage_runners,validate_pp4_config,expected_expert_hashes

class PP4Tests(unittest.TestCase):
    def config(self):
        hf=NS(architectures=["MixtralForCausalLM"],num_hidden_layers=32,num_local_experts=8,hidden_size=4096,
              intermediate_size=14336,num_attention_heads=32,num_key_value_heads=8,vocab_size=32000)
        model=NS(enforce_eager=True,quantization=None,hf_config=hf)
        config=NS(parallel_config=NS(pipeline_parallel_size=4,tensor_parallel_size=1,distributed_executor_backend="mp"),
                  compilation_config=NS(mode=0,cudagraph_mode=0),kernel_config=NS(moe_backend="triton"))
        return config,model
    def test_topology_and_configs_fail_closed(self):
        with patch.dict(os.environ,{"VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY":"1"}):
            config,model=self.config()
            validate_pp4_config(config,model)
            self.assertEqual(config.parallel_config.pipeline_parallel_size,4)
            for field,value in [("pipeline_parallel_size",2),("tensor_parallel_size",2),("enable_expert_parallel",True),
                                ("enable_dbo",True),("distributed_executor_backend","ray")]:
                c,m=self.config();setattr(c.parallel_config,field,value)
                with self.subTest(field=field),self.assertRaises(ValueError):validate_pp4_config(c,m)
            c,m=self.config();m.hf_config.num_hidden_layers=4
            with self.assertRaises(ValueError):validate_pp4_config(c,m)
        with patch.dict(os.environ,{"VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY":"0"}):
            with self.assertRaises(ValueError):validate_pp4_config(*self.config())
    def test_ranges_have_exact_32_global_layers(self):
        ranges=[stage_range(i) for i in range(4)]
        self.assertEqual([n for a,b in ranges for n in range(a,b)],list(range(32)))
        for x in [-1,4,True,1.0]:
            with self.assertRaises(ValueError):stage_range(x)
    def test_global_mapping_rejects_wrong_order_and_extra_runner(self):
        MoERunner=type("MoERunner",(),{})
        runners=[]
        for i in range(32):
            r=MoERunner();r.routed_experts=object();r.layer_name=f"model.layers.{i}.block_sparse_moe.experts";runners.append(r)
        class Decoder:
            def __init__(self,runner):self.runner=runner
            def modules(self):return [self,self.runner]
        for rank in range(4):
            start,end=stage_range(rank)
            model=NS(model=NS(start_layer=start,end_layer=end,layers=[Decoder(r) for r in runners]))
            model.modules=lambda:list(runners[start:end])
            actual,mapping=stage_runners(model,rank)
            self.assertEqual([r["global_layer"] for r in mapping],list(range(start,end)))
            self.assertEqual([r["pager_local_layer"] for r in mapping],list(range(8)))
            self.assertEqual(actual,runners[start:end])
            old=runners[start].layer_name;runners[start].layer_name="model.layers.31.block_sparse_moe.experts"
            with self.assertRaises(ValueError):stage_runners(model,rank)
            runners[start].layer_name=old
            model.modules=lambda:list(runners[start:end])+[runners[(start+8)%32]]
            with self.assertRaises(ValueError):stage_runners(model,rank)

    def test_raw_checkpoint_oracle_has_exact_gate_up_and_expert_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);header={};data=bytearray();weight_map={}
            first=hashlib.sha256();second=hashlib.sha256()
            for expert in range(8):
                pieces={}
                for p in ("w1","w2","w3"):
                    raw=bytes([expert,int(p[-1])])*4
                    name=f"model.layers.0.block_sparse_moe.experts.{expert}.{p}.weight"
                    header[name]={"dtype":"BF16","shape":[2,2],"data_offsets":[len(data),len(data)+len(raw)]}
                    data.extend(raw);weight_map[name]="small.safetensors";pieces[p]=raw
                first.update(pieces["w1"]);first.update(pieces["w3"]);second.update(pieces["w2"])
            encoded=json.dumps(header).encode()
            (root/"small.safetensors").write_bytes(struct.pack("<Q",len(encoded))+encoded+data)
            (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":weight_map}))
            self.assertEqual(expected_expert_hashes(str(root),[{"global_layer":0}]),
                [{"layer":0,"w13_sha256":first.hexdigest(),"w2_sha256":second.hexdigest()}])

if __name__=="__main__":unittest.main()
