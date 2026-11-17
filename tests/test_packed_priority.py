"""K0/K1 provenance, CTA boundaries and actual two-slot priority correctness."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch
from fluxmoe.cuda_codec import CudaCodecError,build_cuda_library,_load_library


class PackedBuildInputTests(unittest.TestCase):
    def test_build_switch_requires_bool_before_compiler_probe(self):
        for value in (0,1,"true",None):
            with self.subTest(value=value),self.assertRaises(ValueError):
                build_cuda_library(packed_global_fallback=value)

    def test_custom_library_without_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"decoder.so";p.write_bytes(b"not a CUDA library")
            with patch.dict(os.environ,FLUXMOE_CUDA_LIBRARY=str(p)),self.assertRaisesRegex(CudaCodecError,"lacks source/artifact provenance"):
                _load_library()


@unittest.skipUnless(os.environ.get("FLUXMOE_TEST_CUDA")=="1","explicit real CUDA correctness opt-in")
class PackedPriorityCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch=torch
        if not torch.cuda.is_available():raise RuntimeError("CUDA explicitly requested but unavailable")
        torch.use_deterministic_algorithms(True)

    def test_actual_compiled_switch_and_kernel_attributes(self):
        from fluxmoe.cuda_codec import packed_build_info
        meta=json.loads(Path(os.environ["FLUXMOE_CUDA_LIBRARY"]).with_suffix(".json").read_text())
        info=packed_build_info()
        self.assertEqual(info["global_fallback"],meta["packed_global_fallback"])
        self.assertEqual(info["block_threads"],128);self.assertEqual(info["max_threads_per_block"],128)
        self.assertEqual(info["static_shared_bytes"],16896 if info["global_fallback"] else 20992)
        self.assertGreater(info["registers_per_thread"],0)

    def test_loaded_binary_disagrees_with_tampered_switch(self):
        original=Path(os.environ["FLUXMOE_CUDA_LIBRARY"])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/original.name;shutil.copy2(original,p)
            meta=json.loads(original.with_suffix(".json").read_text())
            meta["packed_global_fallback"]=not meta["packed_global_fallback"]
            p.with_suffix(".json").write_text(json.dumps(meta))
            with patch.dict(os.environ,FLUXMOE_CUDA_LIBRARY=str(p)),self.assertRaisesRegex(CudaCodecError,"build switch differs"):
                _load_library()
            meta["packed_global_fallback"]=not meta["packed_global_fallback"]
            p.with_suffix(".json").write_text(json.dumps(meta))
            with patch.dict(os.environ,FLUXMOE_CUDA_LIBRARY=str(p)):
                _load_library()  # Cache a correctly described library first.
                meta["packed_global_fallback"]=not meta["packed_global_fallback"]
                p.with_suffix(".json").write_text(json.dumps(meta))
                with self.assertRaisesRegex(CudaCodecError,"build switch differs"):_load_library()

    def test_packed_CTA_boundaries_preserve_guards(self):
        from fluxmoe.codec import compress_bf16
        from fluxmoe.cuda_codec import CudaCompressedTensor
        t=self.torch
        for count in (32767,32768,32769):
            raw=struct.pack('<'+str(count)+'H',*(i%65536 for i in range(count)))
            with CudaCompressedTensor(compress_bf16(raw),decoder="packed") as source:
                out=t.full((count+16,),0x5a5a,dtype=t.uint16,device="cuda")
                source.decode_into(out.data_ptr(),t.cuda.current_stream().cuda_stream);source.check()
                self.assertEqual(out[:count].cpu().numpy().tobytes(),raw)
                self.assertEqual(out[count:].cpu().tolist(),[0x5a5a]*16)

    def test_priority_changes_stream_not_work_or_two_slots(self):
        from experiments.packed_priority.core import PriorityPipeline,SCHEDULERS,frozen
        from fluxmoe.codec import compress_bf16
        from fluxmoe.cuda_codec import CudaCompressedTensor
        t=self.torch;generator=t.Generator().manual_seed(731)
        raw=[t.randn(128,64,generator=generator).mul_(.02).to(t.bfloat16).view(t.uint8).numpy().tobytes() for _ in range(2)]
        sources=[];pipeline=None
        try:
            for w in raw:sources.append(CudaCompressedTensor(compress_bf16(w),decoder="packed"))
            with t.inference_mode():
                inputs,expected,_=frozen.make_inputs_and_reference(t,raw,(128,64),16)
                pipeline=PriorityPipeline(t,raw,sources,(128,64),inputs,expected);pipeline.prime()
                memory=pipeline.memory();self.assertEqual(memory["physical_bf16_slot_bytes"],32768)
                for scheduler in ("gemm_only",*SCHEDULERS):
                    policy=pipeline.select(scheduler);pipeline.prepare(policy)
                    for _ in range(3):pipeline.window(policy)
                    self.assertTrue(pipeline.verify(policy)["bitwise_gemm"])
                    self.assertEqual(pipeline.memory(),memory)
                self.assertLess(pipeline.priorities["high"],pipeline.priorities["load"])
        finally:
            if pipeline is not None:pipeline.close()
            for s in sources:s.close()
