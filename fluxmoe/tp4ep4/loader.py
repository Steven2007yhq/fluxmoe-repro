"""四卡 TP4/EP4 Mixtral 的 FluxMoE 加载器。

vLLM 原生加载完整模型后，把每个 rank 的 routed 专家换成分页视图：12.5% 的投影放在 pinned CPU 内存里按层
H2D，其余在 GPU 上以 FMBF 压缩常驻、按层解码到 VMM 双缓冲。非专家参数、RoPE 缓存等与 vLLM 原生加载完全相同。
"""
from dataclasses import replace

from ..ep2_contract import require
from ..planner import TensorKey
from ..integrations.vllm import VllmPagedAdapter, validate_weight_layout

LOAD_FORMAT = "fluxmoe_tp4ep4"
WORLD = 4
LAYERS = 32
LOCAL_EXPERTS = 2


def cpu_keys(rank):
    """每层一个 gate_up、一个 down 放 CPU，分在不同 rank 上并按层轮转，都取该 rank 的本地专家 0。"""
    return frozenset([TensorKey(layer, 0, "gate_up") for layer in range(LAYERS) if layer % WORLD == rank]
                     + [TensorKey(layer, 0, "down") for layer in range(LAYERS) if (layer + 2) % WORLD == rank])


def inspect_ep4_runner(runner, rank):
    routed = runner.routed_experts
    method = routed.quant_method
    require(type(method).__name__ == "UnquantizedFusedMoEMethod" and routed.quant_config is None, "unquantized MoE required")
    require(getattr(method.unquantized_backend, "name", None) == "TRITON" and method.moe_kernel is not None,
            "postprocessed Triton MoE required")
    parallel = runner.moe_config.moe_parallel_config
    for name, value in dict(tp_size=1, tp_rank=0, ep_size=WORLD, ep_rank=rank, dp_size=1).items():
        require(getattr(parallel, name) == value, "expert parallel config differs: " + name)
    require(parallel.use_ep and not parallel.use_all2all_kernels and not parallel.enable_eplb,
            "TP-driven EP4 with replicated input and TP reduction required")
    require(validate_weight_layout(routed.w13_weight, routed.w2_weight) == (LOCAL_EXPERTS, 4096, 14336),
            "each rank must own two full experts")
    expected = [-1] * (WORLD * LOCAL_EXPERTS)
    for local in range(LOCAL_EXPERTS):
        expected[rank * LOCAL_EXPERTS + local] = local
    require(routed.local_num_experts == LOCAL_EXPERTS and routed.expert_map.detach().cpu().tolist() == expected,
            "expert ownership differs")
    return dict(experts=LOCAL_EXPERTS, hidden=4096, intermediate=14336, ep_rank=rank, expert_map=expected)


class EP4PagedAdapter(VllmPagedAdapter):
    def __init__(self, runners, pager, rank, original_cpu_weights):
        self.ep_rank = rank
        super().__init__(runners, pager, original_cpu_weights)

    def _inspect_runner(self, runner):
        return inspect_ep4_runner(runner, self.ep_rank)


_REGISTERED = False


def register_tp4ep4_loader():
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm.model_executor.model_loader import register_model_loader
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    class Loader(BaseModelLoader):
        def __init__(self, load_config):
            super().__init__(load_config)
            require(not load_config.model_loader_extra_config, "no loader options are supported")
            self.delegate = DefaultModelLoader(replace(load_config, load_format="safetensors"))

        def download_model(self, model_config):
            self.delegate.download_model(model_config)

        def load_weights(self, model, model_config):
            raise RuntimeError("in-place weight reload after paging is unsupported")

        def load_model(self, vllm_config, model_config, prefix=""):
            import torch
            from vllm.distributed import get_ep_group, get_tp_group
            from ..hybrid_pager import HybridCudaMoEPager
            from ..integrations.engine import FluxMoEModelController

            parallel = vllm_config.parallel_config
            require(parallel.tensor_parallel_size == WORLD and parallel.pipeline_parallel_size == 1
                    and parallel.data_parallel_size == 1 and parallel.enable_expert_parallel, "TP4/EP4 required")
            require(model_config.enforce_eager, "eager execution required by the paging hooks")
            rank = get_tp_group().rank_in_group
            require(get_ep_group().rank_in_group == rank, "EP rank must equal TP rank")
            model = self.delegate.load_model(vllm_config=vllm_config, model_config=model_config, prefix=prefix)
            runners = [m for m in model.modules() if type(m).__name__ == "MoERunner" and hasattr(m, "routed_experts")]
            require(len(runners) == LAYERS, "one MoERunner per Mixtral layer required")
            for runner in runners:
                inspect_ep4_runner(runner, rank)
            weights = ([r.routed_experts.w13_weight.detach().to("cpu").contiguous() for r in runners],
                       [r.routed_experts.w2_weight.detach().to("cpu").contiguous() for r in runners])
            keys = cpu_keys(rank)
            pager = HybridCudaMoEPager(*weights, cpu_keys=keys, device=torch.cuda.current_device(),
                                       preparation_backend="native", decoder="packed", max_trace_events=0)
            adapter = EP4PagedAdapter(runners, pager, rank, weights)
            # 原驻留专家的显存在绑定后已无引用，交还给驱动，供 vLLM 随后的 KV 预算使用
            torch.cuda.empty_cache()
            report = dict(topology=dict(tp=WORLD, ep=WORLD, pp=1, dp=1, rank=rank),
                          cpu_keys=sorted([k.layer, k.expert, k.projection] for k in keys),
                          bootstrap_requires_resident_model=True)
            model._fluxmoe_controller = FluxMoEModelController(model, adapter=adapter, pager=pager, loading_report=report)
            return model

    register_model_loader(LOAD_FORMAT)(Loader)
    _REGISTERED = True
