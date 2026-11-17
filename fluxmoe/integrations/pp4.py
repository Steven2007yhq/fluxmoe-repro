"""Experimental CPU-staged TP1/PP4 Mixtral integration, vLLM 0.29.0 only.

Not server-validated. It uses local complete real checkpoints only. The legacy
single-GPU integration retains its guards. A separate explicit option and
separate load formats are required for this candidate.
"""
from __future__ import annotations
from dataclasses import replace
import hashlib
import copy
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import struct
import time
from typing import Any

from .engine import (EnginePagingOptions, FluxMoEModelController, FluxMoEWorkerExtension,
                     _weight_manifest, validate_engine_config)
from .vllm import (SUPPORTED_VLLM_VERSION, VllmPagedAdapter, inspect_runner,
                   installed_vllm_version)

REVISION = "eba92302a2861cdc0098cc54bc9f17cb2c47eb61"
_REGISTERED = False
_DIAGNOSTIC_FILES = []


def start_diagnostic_stack(pp_rank):
    directory=os.environ.get('FLUXMOE_DIAGNOSTIC_STACK_DIR')
    if directory:
        import faulthandler
        path=Path(directory)
        path.mkdir(parents=True,exist_ok=True)
        stream=(path/f'worker-rank{pp_rank}-pid{os.getpid()}.log').open('x')
        _DIAGNOSTIC_FILES.append(stream)
        faulthandler.dump_traceback_later(90,repeat=True,file=stream)
        print(f'FLUXMOE_DIAGNOSTIC_STACK_READY rank={pp_rank} pid={os.getpid()}',flush=True)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def stage_range(pp_rank: int) -> tuple[int, int]:
    require(type(pp_rank) is int and 0 <= pp_rank < 4, "PP rank must be 0..3")
    return pp_rank * 8, (pp_rank + 1) * 8


def validate_pp4_config(config: Any, model_config: Any) -> None:
    p = config.parallel_config
    require(getattr(p, "pipeline_parallel_size", 1) == 4, "experimental path requires PP4")
    require(getattr(p, "distributed_executor_backend", "mp") in {"mp", None}, "use local mp executor")
    # Reuse every legacy mode guard, except the topology handled explicitly here.
    c = copy.copy(config)
    c.parallel_config = copy.copy(p)
    c.parallel_config.pipeline_parallel_size = 1
    validate_engine_config(c, model_config)
    hf = model_config.hf_config
    for key, value in {"num_hidden_layers":32,"num_local_experts":8,"hidden_size":4096,
                       "intermediate_size":14336,"num_attention_heads":32,
                       "num_key_value_heads":8,"vocab_size":32000}.items():
        require(getattr(hf, key, None) == value, "PP4 candidate supports pinned Mixtral only: " + key)
    require(os.environ.get("VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY") == "1",
            "set VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1 before spawning; only selected paging tensors are pinned")


def verify_vllm_source_contract() -> dict:
    spec=importlib.util.find_spec("vllm")
    require(spec is not None and spec.origin is not None,"installed vLLM source unavailable")
    root=Path(spec.origin).parent
    expected=json.loads((Path(__file__).resolve().parent.parent/"pp4_vllm_source_contract.json").read_text())
    for name,digest in expected["files"].items():
        require(hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,"vLLM source contract differs: "+name+"; preserve audit, do not install/update")
    return {"version":expected["version"],"verified_source_files":expected["files"]}


def checkpoint_guard(model: str) -> dict[str, Any]:
    path = Path(model)
    require(path.is_dir(), "local complete checkpoint required; no remote model id")
    manifest_path = path / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    require(manifest["repo_id"] == "mistralai/Mixtral-8x7B-Instruct-v0.1" and manifest["revision"] == REVISION,
            "wrong checkpoint identity")
    require(manifest["status"] in {"downloaded_verified", "offline_import_verified"}, "offline verification incomplete")
    index = json.loads((path / "model.safetensors.index.json").read_text())
    require(len(index["weight_map"]) == 995, "full 995-tensor index required")
    shards = {f"model-{i:05d}-of-00019.safetensors" for i in range(1,20)}
    require(set(index["weight_map"].values()) == shards, "full 19 shards required")
    for name in shards:
        expected = manifest["files"][name]
        require((path/name).is_file() and (path/name).stat().st_size == expected["bytes"], "missing/changed shard " + name)
    return {"revision":REVISION,"manifest_sha256":hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "identity_note":"full SHA256 verification is in offline import; load checks immutable manifest and sizes"}


def stage_runners(model: Any, pp_rank: int) -> tuple[list[Any], list[dict[str, Any]]]:
    """Map pager local positions to GLOBAL decoder indices, rejecting permutations."""
    start, end = stage_range(pp_rank)
    inner = model.model
    require((inner.start_layer, inner.end_layer) == (start, end), "vLLM PP partition differs from fixed 8-layer stages")
    result, mapping = [], []
    for layer in range(start, end):
        decoder = inner.layers[layer]
        candidates = [m for m in decoder.modules() if type(m).__name__ == "MoERunner" and hasattr(m,"routed_experts")]
        require(len(candidates) == 1, f"global layer {layer}: exactly one MoERunner required")
        runner = candidates[0]
        match = re.search(r"(?:^|\.)layers\.(\d+)\.block_sparse_moe(?:\.|$)", str(runner.layer_name))
        require(match is not None and int(match.group(1)) == layer, "global layer/runner identity mismatch")
        require(all(runner is not prior for prior in result), "shared runner across decoder layers")
        result.append(runner)
        mapping.append({"pager_local_layer":len(result)-1,"global_layer":layer,
                        "pp_rank":pp_rank,"runner_name":str(runner.layer_name),"experts":list(range(8))})
    all_runners = [m for m in model.modules() if type(m).__name__ == "MoERunner" and hasattr(m,"routed_experts")]
    require({id(x) for x in result} == {id(x) for x in all_runners}, "unexpected runner outside rank-local decoder range")
    return result, mapping


def expected_expert_hashes(checkpoint: str, mapping: list[dict]) -> list[dict]:
    """Independent raw safetensors byte-order oracle, no vLLM weight loader."""
    root=Path(checkpoint)
    index=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    headers={}
    output=[]
    def update(digest,name):
        filename=index[name];path=root/filename
        if filename not in headers:
            with path.open("rb") as f:
                size=struct.unpack("<Q",f.read(8))[0]
                headers[filename]=(8+size,json.loads(f.read(size)))
        base,header=headers[filename]
        entry=header[name]
        require(entry["dtype"]=="BF16","non-BF16 checkpoint expert")
        start,end=entry["data_offsets"]
        with path.open("rb") as f:
            f.seek(base+start);remaining=end-start
            while remaining:
                block=f.read(min(8*1024*1024,remaining))
                require(bool(block),"truncated raw checkpoint expert")
                digest.update(block);remaining-=len(block)
    for binding in mapping:
        layer=binding["global_layer"];first=hashlib.sha256();second=hashlib.sha256()
        for expert in range(8):
            prefix=f"model.layers.{layer}.block_sparse_moe.experts.{expert}."
            update(first,prefix+"w1.weight");update(first,prefix+"w3.weight")
            update(second,prefix+"w2.weight")
        output.append({"layer":layer,"w13_sha256":first.hexdigest(),"w2_sha256":second.hexdigest()})
    return output


def stage_cpu_weights(runners: list[Any]) -> tuple[list[Any], list[Any]]:
    result = ([], [])
    for runner in runners:
        inspect_runner(runner)
        for collection, name in zip(result, ("w13_weight", "w2_weight")):
            value = getattr(runner.routed_experts, name).detach()
            require(value.device.type == "cpu" and value.is_contiguous(), "CPU staged contiguous experts required")
            require(not value.is_pinned(), "whole-stage CPU restore backup must not be pinned")
            collection.append(value)  # Borrow immutable storage; no second full CPU copy.
    return result


def move_nonexpert_to_cuda(model: Any, runners: list[Any], device: Any) -> dict[str,int]:
    """Keep only w13/w2 storages on host, move parameters AND buffers otherwise."""
    expert_ids = {id(getattr(r.routed_experts,n)) for r in runners for n in ("w13_weight","w2_weight")}
    bytes_moved = 0
    for value in model.parameters():
        if id(value) not in expert_ids:
            bytes_moved += value.numel() * value.element_size()
            value.data = value.data.to(device)
    # Module._apply would move expert tensors too. Assign buffers at owners.
    for module in model.modules():
        for name, value in module._buffers.items():
            if value is not None:
                bytes_moved += value.numel() * value.element_size()
                module._buffers[name] = value.to(device)
    return {"nonexpert_parameter_and_buffer_bytes":bytes_moved}


def register_pp4_loaders() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    version = installed_vllm_version()
    require(version.split("+")[0] == SUPPORTED_VLLM_VERSION, "PP4 inspected for vLLM 0.29.0 only")
    from vllm.model_executor.model_loader import register_model_loader
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    class PP4Loader(BaseModelLoader):
        paged = True
        def __init__(self, load_config):
            super().__init__(load_config)
            extra = dict(load_config.model_loader_extra_config or {})
            require(extra.pop("experimental_pp4", False) is True, "set experimental_pp4=true to opt into unvalidated candidate")
            require(extra.pop("confirm_frozen_cta128", False) is True, "frozen K1 actually uses packed CTA128; explicit confirmation required")
            self.options = EnginePagingOptions.from_dict(extra)
            require(self.options.checkpoint_format == "safetensors", "explicit local safetensors required")
            self.delegate = DefaultModelLoader(replace(load_config,load_format="safetensors",model_loader_extra_config={}))

        def download_model(self, model_config):
            checkpoint_guard(model_config.model)  # Deliberately never delegate download_model.

        def load_weights(self, model, model_config):
            raise RuntimeError("PP4 in-place reload is unsupported")

        def load_model(self, vllm_config, model_config, prefix=""):
            import torch
            from vllm.distributed import get_pp_group
            from vllm.model_executor.model_loader.utils import initialize_model, process_weights_after_loading
            from vllm.utils.torch_utils import set_default_torch_dtype
            from ..cuda_pager import CudaMoEPager
            validate_pp4_config(vllm_config, model_config)
            from ..cuda_codec import packed_build_info
            require(bool(os.environ.get("FLUXMOE_CUDA_LIBRARY")), "set explicit prebuilt K1 FLUXMOE_CUDA_LIBRARY; implicit builds disabled")
            kernel = packed_build_info()
            require(kernel["global_fallback"] is True and kernel["block_threads"] == 128, "confirmed K1 packed binary required")
            source_contract = verify_vllm_source_contract()
            from ..fast_codec import LIBRARY as CPU_LIBRARY
            require(CPU_LIBRARY.is_file(), "prebuild native CPU codec before worker spawn; implicit multiworker builds disabled")
            identity = checkpoint_guard(model_config.model)
            pp_rank = get_pp_group().rank_in_group
            stage_range(pp_rank)
            start_diagnostic_stack(pp_rank)
            device = torch.device("cuda", torch.cuda.current_device())
            from ..cuda_module_mode import module_loading_mode
            loading_mode=module_loading_mode()
            require(loading_mode['driver_mode']=='EAGER','PP4 diagnostic requires verified job EAGER module mode')
            if os.environ.get('FLUXMOE_DIAGNOSTIC_STACK_DIR'):
                print('FLUXMOE_DRIVER_MODULE_MODE '+json.dumps(dict(pp_rank=pp_rank,**loading_mode)),flush=True)
            from ..phase_journal import Journal
            phase_journal = None
            if os.environ.get('FLUXMOE_PHASE_JOURNAL_DIR'):
                folder=Path(os.environ['FLUXMOE_PHASE_JOURNAL_DIR'])
                folder.mkdir(parents=True,exist_ok=True)
                phase_journal=Journal(folder/('loader-rank'+str(pp_rank)+'-pid'+str(os.getpid())+'.jsonl'),pp_rank=pp_rank,phase='engine_initialize',paged=self.paged)
            def timed_load(stage,action,scope='host_API_without_implicit_GPU_fence',**tags):
                if phase_journal is None:return action()
                with phase_journal.span(stage,scope=scope,**tags):return action()
            started = time.perf_counter()
            phases = {}
            torch.cuda.reset_peak_memory_stats(device)
            pager = adapter = None
            model = None
            try:
                with set_default_torch_dtype(torch.bfloat16):
                    with torch.device("cpu"):
                        model = timed_load("CPU_model_construct",lambda:initialize_model(vllm_config=vllm_config,model_config=model_config,prefix=prefix))
                    phases["cpu_model_initialize_seconds"] = time.perf_counter()-started
                    point = time.perf_counter()
                    timed_load("CPU_checkpoint_load",lambda:self.delegate.load_weights(model, model_config))
                    phases["cpu_checkpoint_load_seconds"] = time.perf_counter()-point
                    runners, mapping = stage_runners(model, pp_rank)
                    require(all(r.routed_experts.w13_weight.device.type == "cpu" and r.routed_experts.w2_weight.device.type == "cpu" for r in runners),
                            "CPU initialization unexpectedly allocated expert weights on GPU")
                    point = time.perf_counter()
                    # Official vLLM loader scope moves one quant-method module to
                    # CUDA for postprocessing then restores it to CPU. Dense
                    # modules are similarly processed; it never calls model.to().
                    timed_load("per_module_CUDA_postprocess",lambda:process_weights_after_loading(model,model_config,device))
                    timed_load("device_completion_fence",lambda:torch.cuda.synchronize(device),scope="all_local_GPU_streams_completed")
                    phases["cuda_module_postprocess_seconds"] = time.perf_counter()-point
                    weights = stage_cpu_weights(runners)
                    point = time.perf_counter()
                    weights_manifest = timed_load("loaded_expert_hashes",lambda:_weight_manifest(runners, weights))
                    for row, binding in zip(weights_manifest,mapping):
                        row.update(layer=binding["global_layer"],pager_local_layer=binding["pager_local_layer"],pp_rank=pp_rank)
                    phases["cpu_expert_hash_seconds"] = time.perf_counter()-point
                    point = time.perf_counter()
                    expected = timed_load("independent_checkpoint_hashes",lambda:expected_expert_hashes(model_config.model, mapping))
                    require([{k:row[k] for k in ("layer","w13_sha256","w2_sha256")} for row in weights_manifest] == expected,
                            "vLLM CPU expert tensor layout differs from independent raw checkpoint oracle")
                    phases["independent_checkpoint_expert_hash_seconds"] = time.perf_counter()-point
                    memory = timed_load("nonexpert_H2D_submit",lambda:move_nonexpert_to_cuda(model,runners,device))
                    point = time.perf_counter()
                    if self.paged:
                        pager = timed_load("native_pager_prepare_allocate_upload",lambda:CudaMoEPager(*weights,cpu_fraction=self.options.cpu_fraction,
                            device=device.index,prefetch=self.options.prefetch,
                            max_trace_events=self.options.max_trace_events,preparation_backend="native",decoder="packed",
                            phase_recorder=phase_journal,global_layers=[r["global_layer"]for r in mapping]))
                        adapter = timed_load("VMM_parameter_bind",lambda:VllmPagedAdapter(runners,pager,original_cpu_weights=weights,bind_from_cpu=True))
                    else:
                        for runner in runners:
                            for name in ("w13_weight","w2_weight"):
                                parameter=getattr(runner.routed_experts,name)
                                parameter.data=timed_load("resident_expert_H2D",lambda:parameter.data.to(device),runner=str(runner.layer_name),projection=name)
                    timed_load("device_completion_fence",lambda:torch.cuda.synchronize(device),scope="all_local_GPU_streams_completed")
                    phases["native_pager_prepare_upload_bind_seconds" if self.paged else "resident_expert_upload_seconds"] = time.perf_counter()-point
                    torch.cuda.empty_cache()
                from ..v2_state_bootstrap import prewarm_v2_state_kernels
                bootstrap=timed_load("V2_state_kernel_bootstrap",lambda:prewarm_v2_state_kernels(vllm_config,device))
                if os.environ.get('FLUXMOE_DIAGNOSTIC_STACK_DIR'):
                    print('FLUXMOE_V2_STATE_BOOTSTRAP '+json.dumps(dict(pp_rank=pp_rank,**bootstrap)),flush=True)
                phases['v2_state_kernel_bootstrap_seconds']=bootstrap['seconds_excluded']
                report={"experimental":True,"server_gpu_validated":False,"v2_state_bootstrap":bootstrap,"cuda_module_loading":loading_mode,"topology":{"tp":1,"pp":4,"ep":1,"pp_rank":pp_rank},
                    "logical_ep2_bulk_is_separate":True,"mapping":mapping,"expert_weights":weights_manifest,
                    "bootstrap_requires_resident_model":False,"bootstrap":"CPU checkpoint, per-module CUDA postprocess, native CPU prepare",
                    "attached_before_kv_initialization":True,"vllm_version":version,"phases":phases,
                    "load_total_seconds":time.perf_counter()-started,"cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated(device),
                    "cuda_peak_reserved_bytes":torch.cuda.max_memory_reserved(device),"cpu_max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "cpu_restore_backup_bytes":sum(x.numel()*2 for collection in weights for x in collection) if self.paged else 0,
                    "checkpoint":identity,"packed_kernel":kernel,"checkpoint_experts_bitwise_verified":True,"vllm_source_contract":source_contract,**memory}
                model._fluxmoe_controller=PP4ModelController(model,adapter=adapter,pager=pager,loading_report=report)
                return model.eval()
            except BaseException as original:
                for resource_,cleanup in ((adapter,lambda:adapter.detach(restore_to_device=False)),(pager,lambda:pager.close())):
                    if resource_ is not None:
                        try: cleanup()
                        except BaseException as exc: original.add_note("PP4 cleanup failed: "+repr(exc))
                raise
            finally:
                if phase_journal is not None:phase_journal.close()

    class PP4ResidentLoader(PP4Loader):
        paged = False
    register_model_loader("fluxmoe_pp4_experimental")(PP4Loader)
    register_model_loader("fluxmoe_pp4_resident_experimental")(PP4ResidentLoader)
    _REGISTERED=True


class PP4ModelController(FluxMoEModelController):
    def _before(self,module,args,kwargs):
        import torch
        require(torch.cuda.current_stream().priority == 0, "PP4 candidate fixes normal/equal compute priority")
        diagnostic=bool(os.environ.get('FLUXMOE_DIAGNOSTIC_STACK_DIR'))
        if diagnostic:print(f'FLUXMOE_ROOT_BEFORE_ENTER pid={os.getpid()} completed={self.forward_counts["completed"]}',flush=True)
        result=super()._before(module,args,kwargs)
        if diagnostic:print(f'FLUXMOE_ROOT_BEFORE_EXIT pid={os.getpid()}',flush=True)
        return result

    def _after(self,module,args,kwargs,output):
        if os.environ.get('FLUXMOE_DIAGNOSTIC_STACK_DIR'):print(f'FLUXMOE_ROOT_AFTER_ENTER pid={os.getpid()}',flush=True)
        result=super()._after(module,args,kwargs,output)
        if os.environ.get('FLUXMOE_DIAGNOSTIC_STACK_DIR'):print(f'FLUXMOE_ROOT_AFTER_EXIT pid={os.getpid()} completed={self.forward_counts["completed"]}',flush=True)
        return result


class PP4WorkerExtension(FluxMoEWorkerExtension):
    """Importing this extension registers experimental formats and diagnostics."""
    def _runtime_memory(self):
        import torch
        from ..cuda_module_mode import module_loading_mode
        values={}
        for line in Path('/proc/self/status').read_text().splitlines():
            key,_,value=line.partition(':')
            if key in ('VmRSS','VmHWM','VmPin','VmLck'):
                values[key+'_bytes']=int(value.split()[0])*1024
        device=torch.cuda.current_device()
        driver_free,driver_total=torch.cuda.mem_get_info(device)
        try:
            pinned=torch.cuda.memory.host_memory_stats()
            pinned={key:value for key,value in pinned.items() if key.startswith(('allocated_bytes.','active_bytes.','num_host_'))}
        except (AttributeError,RuntimeError) as exc:
            pinned={'unavailable':repr(exc)}
        return dict(pid=os.getpid(),device=device,gpu_uuid=str(torch.cuda.get_device_properties(device).uuid),
            cuda_module_loading=module_loading_mode(),
            driver_free_bytes=driver_free,driver_total_bytes=driver_total,
            torch_allocated_bytes=torch.cuda.memory_allocated(device),torch_reserved_bytes=torch.cuda.memory_reserved(device),
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            cpu_max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            pinned_torch_allocator=pinned,pinned_peak_note='Per-bucket aggregate approximation from Torch; excludes untracked driver internal buffers',
            **values)

    def fluxmoe_status(self,include_trace=False,hash_kv=False):
        result=super().fluxmoe_status(include_trace=include_trace,hash_kv=hash_kv)
        result['runtime_memory']=self._runtime_memory()
        result['model_runner_type']=type(self.model_runner).__module__+'.'+type(self.model_runner).__name__
        return result

    def fluxmoe_materialization_probe(self,target_pp_rank,samples=20,warmup=5):
        from ..materialization_probe import probe
        return probe(self,target_pp_rank,samples,warmup)

    def fluxmoe_materialization_mark(self):
        from vllm.distributed import get_pp_group
        if (getattr(self,'_fluxmoe_pp4_kv_observers',None) is not None
                or getattr(self,'_fluxmoe_logits_original',None) is not None
                or getattr(self,'_fluxmoe_activation_trace',None) is not None):
            raise RuntimeError('materialization timeline requires KV/logit/activation diagnostic hooks removed')
        controller=getattr(self.model_runner.get_model(),'_fluxmoe_controller',None)
        pager=controller.pager if controller is not None else None
        if pager is None:return {'pp_rank':get_pp_group().rank_in_group,'applicable':False}
        if pager._active or not pager._materialization_diagnostic:
            raise RuntimeError('explicit diagnostic timeline at drained iteration boundary required')
        pager.synchronize()
        return {'pp_rank':get_pp_group().rank_in_group,'applicable':True,'iteration':pager._iteration,
                'trace_events_dropped':pager.counters['trace_events_dropped'],'numeric_hooks_removed':True}

    def fluxmoe_activation_start(self,directory,round_index):
        from ..activation_trace import ActivationTrace
        if getattr(self,'_fluxmoe_activation_trace',None) is not None:
            raise RuntimeError('activation trace already active')
        self._fluxmoe_activation_trace=ActivationTrace(self,directory,round_index)
        return {'pid':os.getpid(),'round':round_index,'diagnostic_only':True}

    def fluxmoe_activation_finish(self):
        trace=getattr(self,'_fluxmoe_activation_trace',None)
        if trace is None:raise RuntimeError('no active activation trace')
        try:return trace.finish()
        finally:self._fluxmoe_activation_trace=None

    def fluxmoe_activation_abort(self):
        trace=getattr(self,'_fluxmoe_activation_trace',None)
        if trace is None:return {'active':False,'hooks_removed':True}
        try:return trace.finish(failed=True)
        finally:self._fluxmoe_activation_trace=None

    def fluxmoe_kv_start(self):
        from ..pp4_kv_checks import install_pp4_kv_observers
        return install_pp4_kv_observers(self)

    def fluxmoe_kv_status(self):
        from ..pp4_kv_checks import pp4_kv_status
        return pp4_kv_status(self)

    def fluxmoe_kv_finish(self):
        from ..pp4_kv_checks import remove_pp4_kv_observers
        return remove_pp4_kv_observers(self)

    def fluxmoe_kv_export(self,directory):
        from ..pp4_kv_checks import export_pp4_kv_references
        return export_pp4_kv_references(self,directory)

    def fluxmoe_fence(self):
        import torch
        torch.cuda.synchronize()
        return {'pid':os.getpid(),'all_local_streams_completed':True}

    def fluxmoe_validate_sources(self):
        controller=getattr(self.model_runner.get_model(),'_fluxmoe_controller',None)
        paged=controller is not None and controller.pager is not None
        if paged:
            controller.pager.synchronize()
        return {'pid':os.getpid(),'paged':paged,'sticky_decoder_errors_checked':paged}

    def fluxmoe_close(self):
        controller=getattr(self.model_runner.get_model(),'_fluxmoe_controller',None)
        pager=controller.pager if controller is not None else None
        arenas=list(pager._arenas.values()) if pager is not None else []
        sources=list(pager._sources.values()) if pager is not None else []
        result=super().fluxmoe_close()
        import torch
        torch.cuda.synchronize()
        result['after_close_memory']=self._runtime_memory()
        if os.environ.get('FLUXMOE_DIAGNOSTIC_STACK_DIR'):
            import faulthandler
            faulthandler.cancel_dump_traceback_later()
        if pager is not None:
            result['pager_lifecycle']=dict(pager_closed=pager._closed,arenas_checked=len(arenas),
                sources_checked=len(sources),all_arenas_closed=all(a.closed for a in arenas),
                all_sources_closed=all(s.closed for s in sources),
                remaining_tensor_leases=sum(a.live_tensor_leases for a in arenas),
                after_close_allocations=pager.memory(),
                expert_parameters_restored_to_cpu=all(
                    getattr(r.routed_experts,n).device.type=='cpu'
                    for r in controller.adapter.runners for n in ('w13_weight','w2_weight')))
        return result

    def fluxmoe_interrupted_cleanup_probe(self):
        """Terminal controlled exception after acquire, using this full stage.

        No further model inference is allowed. Exercise adapter.iteration's
        exceptional synchronization and restore bindings before VMM destruction.
        This checks a Python exception, not SIGKILL or driver failure recovery.
        """
        controller=getattr(self.model_runner.get_model(),'_fluxmoe_controller',None)
        if controller is None or controller.pager is None:
            return dict(applicable=False,reason='resident stage has no pager')
        class ExpectedInterruption(Exception):pass
        observed=False
        try:
            with controller.adapter.iteration():
                controller.pager.acquire(0)
                raise ExpectedInterruption('deliberate exception after first-layer acquire')
        except ExpectedInterruption:
            observed=True
        if not observed or controller.adapter._active or not controller.adapter._failed:
            raise RuntimeError('interrupted adapter did not synchronize and become failed/inactive')
        cleanup=self.fluxmoe_close()
        return dict(applicable=True,exception_observed=observed,adapter_failed=True,adapter_active=False,
            scope='full rank-local stage, controlled Python exception after acquire; terminal cleanup',cleanup=cleanup)

    def fluxmoe_logits_abort(self):
        original=getattr(self,"_fluxmoe_logits_original",None)
        if original is not None:
            self.model_runner.get_model().compute_logits=original
            self._fluxmoe_logits_original=None
        discarded=len(getattr(self,"_fluxmoe_logits_rows",[]))
        self._fluxmoe_logits_rows=[]
        return {"restored":True,"discarded_diagnostic_logit_calls":discarded}

    def fluxmoe_logits_start(self):
        from vllm.distributed import get_pp_group
        group=get_pp_group()
        self._fluxmoe_logits_rows=[]
        self._fluxmoe_logits_original=None
        if group.is_last_rank:
            model=self.model_runner.get_model()
            original=model.compute_logits
            self._fluxmoe_logits_original=original
            def observed(*args,**kwargs):
                logits=original(*args,**kwargs)
                if logits is not None:
                    self._fluxmoe_logits_rows.append(logits.detach().float().cpu().numpy().copy())
                return logits
            model.compute_logits=observed
        return {"pp_rank":group.rank_in_group,"active":group.is_last_rank}

    def fluxmoe_logits_finish(self,directory):
        from vllm.distributed import get_pp_group
        import numpy as np
        group=get_pp_group()
        original=getattr(self,"_fluxmoe_logits_original",None)
        if original is None:return {"pp_rank":group.rank_in_group,"active":False}
        self.model_runner.get_model().compute_logits=original
        self._fluxmoe_logits_original=None
        path=Path(directory)/"logits.pp3.npz"
        rows=self._fluxmoe_logits_rows
        require(rows,"no logits observed")
        with path.open("xb") as stream:
            np.savez(stream,**{f"call_{i:05d}":value for i,value in enumerate(rows)})
        self._fluxmoe_logits_rows=[]
        return {"pp_rank":group.rank_in_group,"active":True,"filename":str(path),
                "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"calls":len(rows)}



if importlib.util.find_spec("vllm") is not None:
    register_pp4_loaders()
