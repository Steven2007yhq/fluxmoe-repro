"""Long H/B loader configuration with a witnessed native private host pool."""

from copy import copy
import os
from pathlib import Path

from fluxmoe.tp2pp1.pp1_long_config import GPU_KV, HOST_KV, KV_LAYOUT, need, validate_long_config
from fluxmoe.tp2pp1.pp1_long_witness import PAYLOAD_BYTES, connector_config


def method_kv_transfer_options(directory):
    return connector_config(directory, HOST_KV)


def validate_long_method_config(config, model_config):
    transfer = config.kv_transfer_config
    cache = config.cache_config
    directory = Path(os.environ["FLUXMOE_PP1_LONG_KV_WITNESS"])
    expected = method_kv_transfer_options(directory)
    need(directory.is_absolute() and directory.is_dir() and transfer is not None
         and all(getattr(transfer, key) == value for key, value in expected.items())
         and transfer.kv_connector_extra_config["offload_prompt_only"] is False,
         "witnessed native private KV configuration differs")
    need(cache.kv_offloading_size is None and cache.kv_offloading_backend == "native"
         and cache.num_gpu_blocks_override == GPU_KV // PAYLOAD_BYTES
         and os.environ.get("VLLM_KV_CACHE_LAYOUT") == KV_LAYOUT,
         "native KV budgets or layout differ")
    # The explicit connector carries the host byte budget. Project only these
    # already validated fields into the retained long loader's native view.
    base_view = copy(config)
    base_view.cache_config = copy(cache)
    base_view.cache_config.kv_offloading_size = HOST_KV // 2**30
    base_view.kv_transfer_config = copy(transfer)
    base_view.kv_transfer_config.kv_connector = "OffloadingConnector"
    base_view.kv_transfer_config.kv_connector_module_path = None
    base_view.kv_transfer_config.kv_connector_extra_config = {"cpu_bytes_to_use": HOST_KV}
    validate_long_config(base_view, model_config)
