"""Use the native CPU connector with the existing private pinned allocation path."""

import json
import os
import time
from pathlib import Path

from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

from fluxmoe.tp2pp1.pp1_long_config import need, point_host_kv


BLOCK_BYTES_PER_RANK = 2**20


class PrivateRankCPUOffloadingSpec(CPUOffloadingSpec):
    """Keep native transfers and accounting with one physical backing per TP rank."""

    def _uses_shared_region(self) -> bool:
        return False

    def create_worker(self, kv_caches):
        rank = self.config.parallel.rank
        need(rank in (0, 1) and self.config.parallel.world_size == 2,
             "long host KV requires exactly two TP ranks")
        need(self.offload_prompt_only is False, "long host KV must also store decode blocks")
        cpu_bytes = point_host_kv()
        blocks = cpu_bytes // 2 // BLOCK_BYTES_PER_RANK
        need(self.extra_config["cpu_bytes_to_use"] == cpu_bytes, "long host KV byte limit differs")
        need(self.num_blocks == blocks and self.blocks_per_chunk == 1
             and self.cpu_page_size_per_worker == BLOCK_BYTES_PER_RANK
             and self.kv_bytes_per_chunk == 2 * BLOCK_BYTES_PER_RANK
             and self.replicated_layout is False, "private host KV block geometry differs")
        page_bytes = [row.page_size_bytes for row in kv_caches.tensors]
        need(sum(page_bytes) == BLOCK_BYTES_PER_RANK, "actual worker KV tensor pages differ")
        receipt_dir = Path(os.environ["FLUXMOE_PP1_LONG_KV_RECEIPTS"])
        need(receipt_dir.is_absolute() and receipt_dir.is_dir(), "missing dedicated host KV receipt directory")
        worker = super().create_worker(kv_caches)
        try:
            store = worker._store_handler
            load = worker._load_handler
            cpu_tensors = store.dst_tensors
            need(worker._mmap_region is None and len(cpu_tensors) == len(page_bytes) == len(load.src_tensors),
                 "unexpected host KV backing")
            need(len({id(tensor) for tensor in cpu_tensors}) == len(page_bytes),
                 "duplicate private host KV tensors")
            need(all(tensor is other and tensor.device.type == "cpu" and tensor.is_pinned()
                     and tuple(tensor.shape) == (blocks, size)
                     for tensor, other, size in zip(cpu_tensors, load.src_tensors, page_bytes, strict=True)),
                 "private host KV pages must be pinned and shared by both transfer directions")
            total = sum(tensor.numel() * tensor.element_size() for tensor in cpu_tensors)
            need(total == cpu_bytes // 2, "actual private host KV bytes differ")
            receipt = receipt_dir / f"host-kv-rank{rank}-pid{os.getpid()}.json"
            with receipt.open("x", encoding="utf-8") as stream:
                json.dump({
                    "status": "NATIVE_PRIVATE_PINNED_HOST_KV_ALLOCATED",
                    "rank": rank,
                    "pid": os.getpid(),
                    "created_unix_ns": time.time_ns(),
                    "bytes": total,
                    "blocks": blocks,
                    "page_bytes": BLOCK_BYTES_PER_RANK,
                    "distinct_buffers": len(cpu_tensors),
                    "decode_blocks_enabled": True,
                    "stock_worker_type": type(worker).__name__,
                    "shared_mmap": False,
                    "formal_performance_allowed": False,
                    "full_model_audit_passed": False,
                }, stream, indent=2, allow_nan=False)
                stream.write("\n")
            return worker
        except BaseException as original:
            try:
                worker.shutdown()
            except BaseException as cleanup:
                original.add_note("native host KV cleanup failed: " + repr(cleanup))
            raise
