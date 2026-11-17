"""Bind frozen H/B evidence to one reference attempt across the observed reboot."""

import hashlib
import json
from pathlib import Path
import socket

from fluxmoe.tp2pp1.pp1_long_capture import validate_fences as method_fences
from fluxmoe.tp2pp1.pp1_long_driver import digest, read_json, require


ALIGNMENT_NAME = "REFERENCE_ALIGNMENT.json"
ALIGNMENT_SHA256 = "77cb5136d84c78b1dfd006c0aa8c5f72de42078b829fc88cb8eb1ae169a7f533"
ARMS = ("H", "B")
LIMIT_KEYS = (
    ("aggregate_rss_bytes", "owned_rss_cap_bytes"),
    ("work_bytes", "work_cap_bytes"),
    ("numeric_bytes", "numeric_cap_bytes"),
)


def bound_json(path, expected_sha, label):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected_sha, f"{label} hash differs")
    return json.loads(data)


def read_alignment(inputs):
    alignment = bound_json(inputs / ALIGNMENT_NAME, ALIGNMENT_SHA256, "reference alignment")
    require(alignment["schema"] == 1 and set(alignment["arms"]) == set(ARMS),
            "frozen H/B alignment inventory differs")
    prior, host = alignment["previous_reference_host"], alignment["reference_host"]
    short = alignment["short_alignment_evidence"]
    require(short["boot_id"] == prior["boot_id"] != host["boot_id"]
            and prior["node"] == host["node"]
            and prior["boot_started_unix"] <= short["finished_unix"] < host["boot_started_unix"],
            "prior short reference boot or reboot chronology differs")
    return alignment


def current_host():
    boot_path = Path("/proc/sys/kernel/random/boot_id")
    boot = boot_path.read_text().strip()
    boot_started = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                        if line.startswith("btime "))
    require(boot == boot_path.read_text().strip(), "reference boot changed during observation")
    return dict(boot_id=boot, boot_started_unix=boot_started, node=socket.gethostname())


def verify_sampler_installation(root, alignment):
    actual = {name: digest(root / name) for name in alignment["target_sampler_sha256"]}
    require(actual == alignment["target_sampler_sha256"], "native sampler source differs from the verified short replay")
    return actual


def verify_checkpoint(checkpoint, alignment):
    files = checkpoint["files"]
    shards = {f"model-{index:05d}-of-00019.safetensors" for index in range(1, 20)}
    require(checkpoint["manifest_sha256"] == alignment["checkpoint_manifest_sha256"]
            and {name for name in files if name.endswith(".safetensors")} == shards
            and files["generation_config.json"]["sha256"] == alignment["generation_config_sha256"],
            "checkpoint, model shards or generation configuration differ from the H/B lineage")


def tracker_receipt(work, state, gate):
    path = work / "control/resources.jsonl"
    with path.open() as stream:
        samples = [json.loads(line) for line in stream]
    require(bool(samples), "resource tracker has no samples")
    owner = state["supervisor"]
    limits = state["limits"]
    require(all(row["supervisor"]["pid"] == owner["pid"]
                and row["supervisor"]["start_ticks"] == owner["start_ticks"] for row in samples)
            and all(a["monotonic"] < b["monotonic"] for a, b in zip(samples, samples[1:]))
            and state["started_unix"] <= samples[0]["unix_time"] <= samples[-1]["unix_time"] <= state["finished_unix"]
            and samples[0]["monotonic"] <= gate["started_monotonic_ns"] / 10**9 <= samples[-1]["monotonic"]
            and all(0 <= row[field] <= limits[cap] for row in samples for field, cap in LIMIT_KEYS),
            "resource tracker coverage, supervisor identity or original cap differs")
    return dict(rows=len(samples), first_unix=samples[0]["unix_time"], last_unix=samples[-1]["unix_time"],
                sha256=digest(path))


def check_post_hash_gate(work, state, config, role):
    gate = read_json(work / f"control/gpu-before-{role}.json")
    preflight = read_json(work / "preflight.json")
    launch = gate["launch_binding"]
    require(gate["admission_passed"] is True and gate["registered_processes_match"] is True
            and gate["selected_NV4"] is True and gate["selected_compute_rows"] == []
            and gate["gpu_memory_admissible"] is True
            and gate["gpu_uuids"] == config["gpu_uuids"]
            and gate["observed_boot_id"] == launch["boot_id"] == state["boot_id"] == config["boot_id"]
            and launch["attempt_id"] == state["attempt_id"]
            and launch["supervisor"] == state["supervisor"] and launch["qualification"] == state["worker"]
            and launch["preflight_sha256"] == digest(work / "preflight.json")
            and launch["config_sha256"] == preflight["config_sha256"] == state["config_sha256"] == digest(work / "config.json")
            and preflight["all_checkpoint_files_hashed"] is True
            and 0 < preflight["checkpoint_hashes_finished_monotonic_ns"]
            == launch["hashes_finished_monotonic_ns"] <= gate["started_monotonic_ns"],
            f"{role} post-hash admission is not bound to the original process and checkpoint")
    return gate, preflight


def verify_terminal(work, state, config, gate):
    after = read_json(work / "control/gpu-after.json")
    require(state["status"] == "success" and state["phase"] == "finished"
            and state["worker_returncode"] == 0 and state["timeout_seconds"] == 7200
            and state["boot_id"] == config["boot_id"]
            and all(state["limits"][cap] == config[cap] for _, cap in LIMIT_KEYS)
            and state["limits"]["host_kv_bytes"] == config["host_kv_bytes"]
            and state["worker_group_before_cleanup"] == state["worker_group_remaining"] == []
            and state["result_sha256"] == digest(work / "result.json")
            and state["formal_performance_allowed"] is False
            and after["selected_devices_idle"] is True and after["selected_compute_rows"] == []
            and after["gpu_uuids"] == config["gpu_uuids"],
            "original supervisor result, process group closure or terminal GPU evidence differs")
    return tracker_receipt(work, state, gate)


def verify_method(work, marker, arm, alignment, binding):
    expected = alignment["arms"][arm]
    for name, sha in expected["work_sha256"].items():
        require(digest(work / name) == sha, f"{arm} original evidence hash differs: {name}")
    for name, sha in expected["marker_sha256"].items():
        require(digest(marker / name) == sha, f"{arm} original single-start marker hash differs: {name}")
    state = read_json(work / "control/execution.json")
    config = read_json(work / "config.json")
    result = read_json(work / "result.json")
    host = alignment["reference_host"]
    node = read_json(work / "control/environment.json")["node"]
    require(all(state[key] == expected[key] for key in ("work", "boot_id", "attempt_id", "result_sha256"))
            and all(state[key] == binding[arm][key] for key in ("boot_id", "attempt_id", "result_sha256"))
            and binding[arm]["recovered_manifest_sha256"] == expected["recovered_manifest_sha256"]
            and read_json(marker / "supervisor.stdout") == state
            and (marker / "supervisor.exit").read_bytes() == b"0\n"
            and (marker / "boot_id").read_text().strip() == state["boot_id"]
            and node == host["node"] and state["boot_id"] != host["boot_id"]
            and state["started_unix"] <= state["finished_unix"] < host["boot_started_unix"],
            f"{arm} original boot, marker, attempt or chronology differs")
    require(result["status"] == "PP1_LONG_METHOD_EVIDENCE_PASSED_REFERENCE_PENDING"
            and (result["arm"], result["requests"], result["output_tokens"],
                 result["owned_rank_fences"], result["witnessed_restores"]) == (arm, 32, 131072, 2, 17)
            and result["formal_performance_allowed"] is result["full_model_audit_passed"] is False
            and result["config_sha256"] == state["config_sha256"]
            and all(expected["work_sha256"][name] == sha for name, sha in result["evidence"].items()),
            f"{arm} original qualification result differs")
    gate, preflight = check_post_hash_gate(work, state, config, "method")
    tracker = verify_terminal(work, state, config, gate)
    method = work / "method"
    fences = method_fences(read_json(method / "fences.json"), config["gpu_uuids"],
                           initial=read_json(method / "installed.json"))
    exits = read_json(method / "worker-exits.json")
    parent_exit = read_json(work / "method-exit.json")
    require(len(exits) == 2 and {row["pid"] for row in exits} == {row["pid"] for row in fences}
            and all(row["exitcode"] == 0 for row in exits)
            and parent_exit["returncode"] == 0 and parent_exit["pid"] == read_json(work / "method-started.json")["pid"]
            and digest(method / "outputs.json") == binding[arm]["outputs_sha256"]
            and digest(method / "kv-audit.json") == binding[arm]["kv_proof_sha256"],
            f"{arm} method parent, rank exits or replay evidence differs")
    verify_checkpoint(preflight["checkpoint"], alignment)
    return dict(arm=arm, work=state["work"], node=node, boot_id=state["boot_id"],
                attempt_id=state["attempt_id"], result_sha256=state["result_sha256"],
                started_unix=state["started_unix"], finished_unix=state["finished_unix"],
                supervisor=state["supervisor"], qualification=state["worker"],
                parent_exit=parent_exit, worker_exits=exits, rank_fences=len(fences),
                worker_group_remaining=state["worker_group_remaining"], tracker=tracker), preflight["checkpoint"]


def pair_methods(alignment, binding, locations, host):
    require(host == alignment["reference_host"], "reference host or boot differs from the sealed observation")
    arms = {}
    checkpoints = {}
    for arm in ARMS:
        arms[arm], checkpoints[arm] = verify_method(*locations[arm], arm, alignment, binding)
    require(checkpoints["H"] == checkpoints["B"], "H and B checkpoint inventories differ")
    return dict(reference_host=host, completed_methods=arms, same_boot=False), checkpoints["B"]


def pair_from_target(alignment, binding, config, work):
    host = current_host()
    require(host["boot_id"] == config["boot_id"] and str(work) == alignment["reference_work"],
            "reference boot or single-start work path differs")
    locations = {arm: (Path(row["work"]), Path(row["marker"])) for arm, row in alignment["arms"].items()}
    return pair_methods(alignment, binding, locations, host)
