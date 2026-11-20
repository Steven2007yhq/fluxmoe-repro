"""RPCs for the original static pager and long method capture."""

import os
from pathlib import Path
import types

from fluxmoe.tp2pp1.pp1_long_config import need, read
from fluxmoe.tp2pp1 import pp1_long_capture as capture


def install_static(worker, bridge=True):
    from fluxmoe.tp2pp1.pp1_cache import expected
    from fluxmoe.tp2pp1.pp1_policy import key_text
    from fluxmoe.tp2pp1.pp1_runtime import Bridge, PaperController
    from fluxmoe.tp2pp1.retirement_switch import functions

    controller = worker.model_runner.model._fluxmoe_controller
    need(isinstance(controller, PaperController) and controller.bridge is None
         and controller.manager.suspend_actuation, "long method requires the original static PP1 controller")
    pager = controller.pager
    identity = capture._identity(worker)
    rank = identity["rank"]
    arm = os.environ["FLUXMOE_STATIC_ARM"]
    planned = read(Path(os.environ["FLUXMOE_PAPER_PLANS"]))["ranks"][str(rank)]
    placement = pager.state.snapshot()
    backends = {key_text(key): value for key, value in placement.backends.items()}
    receipt = expected(rank, arm)
    need(pager.rank == rank and placement.version == 0 and sorted(pager.residents) == planned["plan"]["resident_layers"]
         and not pager.prepared
         and backends == planned["plan"]["backends"] and pager.prefetch_enabled,
         "actual static backend placement differs")
    need({key_text(key) for key in pager._host} == set(receipt["cpu_keys"])
         and {key_text(key) for key in pager._sources} == {k for k, v in backends.items() if v == "compressed"}
         and all(value.is_pinned() for value in pager._host.values()),
         "actual pinned expert and compressed source inventory differs")
    need(controller.loading_report["independent_raw_oracle_verified"] is True
         and controller.loading_report["CPU_placement"]["plan"] == planned,
         "original short loader proof or long placement differs")
    pager.state.metadata._collect = types.MethodType(functions(type(pager.state.metadata))["B"],
                                                     pager.state.metadata)
    if bridge:
        controller.bridge = Bridge(worker, controller.manager)
    worker._long_static_baseline = dict(pager.counters)
    return dict(identity, placement=backends, independent_checkpoint_oracle=True,
                CPU_expert_bytes=receipt["h2d_bytes"], compressed_sources=len(pager._sources),
                native_CTA128=controller.loading_report["packed_kernel"])


def finish_method(worker):
    from fluxmoe.tp2pp1.pp1_cache import expected

    evidence = capture.finish(worker)
    controller = worker.model_runner.model._fluxmoe_controller
    pager = controller.pager
    baseline = worker._long_static_baseline
    counters = {key: value - baseline[key] for key, value in pager.counters.items()}
    per_forward = expected(pager.rank, os.environ["FLUXMOE_STATIC_ARM"])
    steps = evidence["steps"]
    need(steps > 0 and pager.state.snapshot().version == 0 and not pager.prepared
         and counters["iterations"] == steps and counters["h2d_copies"] == steps * per_forward["h2d_copies"]
         and counters["decode_launches"] == steps * per_forward["decode_launches"]
         and counters["trace_events_dropped"] == 0,
         "actual compressed and CPU expert work differs from the static workload")
    controller.close()
    need(controller.closed and controller.bridge is None, "static pager teardown is incomplete")
    return dict(evidence, static_counters=counters, controller_closed=True)
