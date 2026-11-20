"""Long H/B loader configuration with a witnessed native private host pool."""

from copy import copy
import os
from pathlib import Path

from fluxmoe.tp2pp1.pp1_long_config import HOST_KV, KV_LAYOUT, need, point_gpu_kv, point_host_kv, validate_long_config
from fluxmoe.tp2pp1.pp1_long_witness import PAYLOAD_BYTES, connector_config


def method_kv_transfer_options(directory):
    return connector_config(directory, HOST_KV)


def timing_kv_transfer_options():
    """计时运行：原生 OffloadingConnector 加同一私有 host 池，不做见证哈希；host 池大小取自点配置。"""
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": point_host_kv(),
            "blocks_per_chunk": 1,
            "offload_prompt_only": False,
            "spec_name": "PrivateRankCPUOffloadingSpec",
            "spec_module_path": "fluxmoe.tp2pp1.pp1_long_private_kv",
        },
    }


def validate_long_method_config(config, model_config):
    transfer = config.kv_transfer_config
    cache = config.cache_config
    # 设置了见证目录时用见证连接器，否则为计时运行的原生连接器
    witness = os.environ.get("FLUXMOE_PP1_LONG_KV_WITNESS")
    expected = method_kv_transfer_options(Path(witness)) if witness else timing_kv_transfer_options()
    need((witness is None or Path(witness).is_absolute() and Path(witness).is_dir()) and transfer is not None
         and all(getattr(transfer, key) == value for key, value in expected.items())
         and transfer.kv_connector_extra_config["offload_prompt_only"] is False,
         "witnessed native private KV configuration differs")
    need(cache.kv_offloading_size is None and cache.kv_offloading_backend == "native"
         and cache.num_gpu_blocks_override == point_gpu_kv() // PAYLOAD_BYTES
         and os.environ.get("VLLM_KV_CACHE_LAYOUT") == KV_LAYOUT,
         "native KV budgets or layout differ")
    # The explicit connector carries the host byte budget. Project only these
    # already validated fields into the retained long loader's native view.
    base_view = copy(config)
    base_view.cache_config = copy(cache)
    base_view.cache_config.kv_offloading_size = point_host_kv() // 2**30
    base_view.kv_transfer_config = copy(transfer)
    base_view.kv_transfer_config.kv_connector = "OffloadingConnector"
    base_view.kv_transfer_config.kv_connector_module_path = None
    base_view.kv_transfer_config.kv_connector_extra_config = {"cpu_bytes_to_use": point_host_kv()}
    validate_long_config(base_view, model_config)
