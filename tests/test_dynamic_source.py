"""引擎压缩源（DynamicSource，只走 dfloat11 路径）：CPU 生成的索引、GPU 解码与显存核算。"""
import os
import struct
import time
import unittest

from fluxmoe import codec


def weight_like(count, seed=20261118):
    import torch
    generator = torch.Generator().manual_seed(seed)
    weights = (torch.randn(count, generator=generator) * 0.02).to(torch.bfloat16)
    return weights.view(torch.uint16).numpy().tobytes()


def long_codes():
    frequencies = [1, 1]
    for _ in range(18):
        frequencies.append(sum(frequencies[-2:]))
    return b"".join(struct.pack("<H", (e << 7) | (e & 127) | ((e % 2) << 15)) * n for e, n in enumerate(frequencies))


def reference_index(encoded):
    """由码长表逐码累加出码字边界，按定义算出每 64 bit 段的 gap 与每 512 段的起点。"""
    _, _, _, header, n, bits, _, _, lengths = codec._HEADER.unpack_from(encoded)
    words = struct.unpack(f"<{n}H", codec.decompress_bf16(encoded))
    segments = ((bits + 7) // 8 + 7) // 8
    blocks = (segments + 511) // 512
    gaps, positions, end = [0] * (512 * blocks), [0] * blocks + [n], 0
    for i, word in enumerate(words):
        start, end = end, end + lengths[(word >> 7) & 255]
        for s in range(start // 64 + 1, min(end // 64, segments - 1) + 1):
            gaps[s] = end - 64 * s
            if s % 512 == 0:
                positions[s // 512] = i + 1
    packed = [0] * (80 * blocks + 1)
    for s, gap in enumerate(gaps):
        bit = 5 * s
        packed[bit // 32] |= (gap << (bit % 32)) & 0xFFFFFFFF
        if bit % 32 > 27:
            packed[bit // 32 + 1] |= gap >> (32 - bit % 32)
    return packed, positions


class DynamicIndexTests(unittest.TestCase):
    def test_cpu_index_matches_code_boundaries(self):
        from fluxmoe.fast_codec import compress, prepare
        cases = {"one": b"\x81\x3f", "long_codes": long_codes(), "weights": weight_like(200_001)}
        for name, raw in cases.items():
            with self.subTest(name=name):
                encoded = compress(raw)
                prepared = prepare(encoded)
                gaps, positions = reference_index(encoded)
                self.assertEqual(prepared["dfloat11_gaps"].tolist(), gaps)
                self.assertEqual(prepared["dfloat11_positions"].tolist(), positions)
                self.assertEqual(prepared["dfloat11_largest"], max(b - a for a, b in zip(positions, positions[1:])))


@unittest.skipUnless(os.environ.get("FLUXMOE_TEST_CUDA") == "1",
                     "Set FLUXMOE_TEST_CUDA=1 and FLUXMOE_CUDA_LIBRARY to a dynamic=True build")
class DynamicSourceCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch

    def decode(self, source, stream):
        output = self.torch.full((source.count + 9,), 0x5A5A, dtype=self.torch.uint16, device="cuda")
        source.decode_into(output.data_ptr(), stream.cuda_stream)
        stream.synchronize()
        source.check()
        self.assertEqual(output[source.count:].tolist(), [0x5A5A] * 9)
        return output[:source.count].cpu().numpy().tobytes()

    def test_sync_and_async_sources_decode_exactly_with_planned_bytes(self):
        from fluxmoe.fast_codec import compress
        from fluxmoe.paper_policy import native_bytes
        from fluxmoe.paper_sources import DynamicSource
        torch = self.torch
        management, consumer = torch.cuda.Stream(), torch.cuda.Stream()
        for name, raw in {"one": b"\x81\x3f", "long_codes": long_codes(), "weights": weight_like(3_000_001)}.items():
            encoded = compress(raw)
            for async_create in (False, True):
                with self.subTest(name=name, async_create=async_create):
                    source = DynamicSource(encoded, 0, management, async_create)
                    self.assertEqual(source.device_bytes, native_bytes(len(encoded), len(raw) // 2))
                    self.assertEqual(self.decode(source, consumer), raw)
                    retirement = source.retire()
                    self.assertIsNotNone(retirement)
                    while not retirement.poll():
                        time.sleep(0.001)

    def test_rejects_codebooks_outside_dfloat11(self):
        from fluxmoe.cuda_codec import CudaCodecError
        from fluxmoe.fast_codec import compress
        from fluxmoe.paper_sources import DynamicSource
        stream = self.torch.cuda.Stream()
        with self.assertRaisesRegex(CudaCodecError, "exponents < 240"):
            DynamicSource(compress(struct.pack("<65536H", *range(65536))), 0, stream)


if __name__ == "__main__":
    unittest.main()
