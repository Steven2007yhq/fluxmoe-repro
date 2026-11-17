"""全长 step 0–6206 回放的冻结输入与语义边界（由 step 0–396 短回放扩展）。"""

from hashlib import file_digest
from importlib import util
from itertools import islice
import json
from pathlib import Path


STEPS = 6207
REQUESTS = 32
INPUT_TOKENS = 132633
PREDICTIONS = 131072
SAMPLE_STEPS = (372, 373, 374)
REQUEST = "sharegpt-p32-15"
SECOND_REQUEST = "sharegpt-p32-16"
DETAIL_LAYERS = range(12)
WRITE_STEP, READ_STEP = 373, 374
WRITE_LAYER, WRITE_POSITION = 11, 459
PLAN = "STEP373_PLAN.json"
BLOCK_SIZE = 16
Q_HEADS, KV_HEADS, HEAD_DIM = 16, 4, 128
HIDDEN, VOCAB = 4096, 32000
TOLERANCES = {"attention": (0.001, 0.01), "strict": (1e-5, 1e-5)}
FLAGS = dict(formal_performance_allowed=False, full_model_audit_passed=False)
ROLES = {
    "B": ("method", 2, 32, 4096, "PP1_STEP373_B_CAPTURED"),
    "reference": ("reference", 4, 16, 10240, "PP2_STEP373_RESIDENT_BF16_CAPTURED"),
}
LAYOUT = "REPLAY_LAYOUT.jsonl"
SOURCE = "SHORT_SOURCE_PINS.json"
ORIGIN_LAYOUT = "REPLAY_LAYOUT.jsonl"
ORIGIN = "STEP395_ORIGIN.json"
REFERENCE_PREDICTIONS = "LONG_REFERENCE_PREDICTIONS.json"
DELIVERY_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_PATH = DELIVERY_ROOT / "SHORT_RUNTIME.json"
INPUT_HASHES = {
    "REPLAY_LAYOUT.jsonl": "6cdf99f5a6d84dcac28a8fae9f98ff9a6e14134b2b146d8510cb2cda004c670e",
    "SHORT_SOURCE_PINS.json": "8140f0ba7ea46a8461221538f715960bfcb090108ffaaafbf8b49a0a585b2a2c",
    "REFERENCE_PLAN.json": "d20e7e1766f46a1d4eebecfc4dace6146b5f5610a667c08653e57ef550089aef",
    "REQUEST_MANIFEST.json": "a4013c4615a9c8f35383c2bff4d2438d06b6319f6258ce27c9e243a2d4c923a1",
    "REPLAY_HISTORIES.json": "e84124ab584b0d08deb487aa715157f21fe82063c85a5a36074e160345730329",
    "STEP395_ORIGIN.json": "e1e8c5dd0db130ab9957145e4e36c706fda71a371ca3bfcbaf4bd7630cef38d3",
    "LONG_REFERENCE_PREDICTIONS.json": "984d844d98df1d7e03e9c5d99994c87c4371e80ea11fe4e883fe0e9364d7bb26",
    PLAN: "e0584eae647d09bd322ca14a5c8d368d93841b2c43c48984a0919f86ef87c3aa",
}
ORIGIN_LAYOUT_SHA = "6cdf99f5a6d84dcac28a8fae9f98ff9a6e14134b2b146d8510cb2cda004c670e"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def target_row(layout, request_id=REQUEST):
    index, row = next((i, row) for i, row in enumerate(layout["rows"]) if row["request_id"] == request_id)
    offset = {REQUEST: 86, SECOND_REQUEST: 131}[request_id]
    need(layout["step"] in SAMPLE_STEPS and len(layout["rows"]) == REQUESTS
         and layout["num_tokens"] == layout["padded_tokens"] == REQUESTS
         and all(r["end"] == r["start"] + 1 and not r["is_prefilling"] for r in layout["rows"])
         and (row["start"], row["end"]) == (layout["step"] + offset, layout["step"] + offset + 1),
         "short diagnostic requires the frozen 32-row single-query layout")
    return index, row


def write_capture(step, layer):
    return step == WRITE_STEP and layer == WRITE_LAYER


def runtime():
    return load(RUNTIME_PATH)


def own_work(role):
    return Path(runtime()["work_prefix"] + "." + role)


def own_marker(role):
    return Path(runtime()["target_package"]) / f"manual-start-once-{role}"


def host_snapshot():
    import socket

    boot_path = Path("/proc/sys/kernel/random/boot_id")
    boot = boot_path.read_text().strip()
    boot_started = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                        if line.startswith("btime "))
    need(boot == boot_path.read_text().strip(), "boot changed during host observation")
    return dict(node=socket.gethostname(), boot_id=boot, boot_started_unix=boot_started)


def origin(inputs):
    path = inputs / ORIGIN
    need(digest(path) == INPUT_HASHES[ORIGIN], "original diagnostic lineage differs")
    return load(path)


def read_inputs(folder):
    for name, sha in INPUT_HASHES.items():
        need(digest(folder / name) == sha, f"frozen diagnostic input differs: {name}")
    layout = list(rows(folder / LAYOUT))
    requests = load(folder / "REQUEST_MANIFEST.json")["requests"]
    histories = load(folder / "REPLAY_HISTORIES.json")
    prior_reference = load(folder / REFERENCE_PREDICTIONS)
    lineage = load(folder / ORIGIN)
    prompts = {r["request_id"]: r["prompt_token_ids"] for r in requests}
    need(len(layout) == STEPS and len(prompts) == len(requests) == REQUESTS
         and list(prompts) == list(histories) == list(prior_reference)
         and all(len(histories[key]) == len(prompt) + 4096
                 and histories[key][:len(prompt)] == prompt for key, prompt in prompts.items()),
         "diagnostic request or history extent differs")
    covered = {key: 0 for key in prompts}
    outputs = {key: 0 for key in prompts}
    for step, frame in enumerate(layout):
        token_ids, positions = [], []
        keys = set()
        for row in frame["rows"]:
            key, start, end, prefill = (row[k] for k in ("request_id", "start", "end", "prefill_len"))
            # 被抢占后恢复的请求以当时的历史长度重新 prefill，并可能重算最后几个 token
            need(key in prompts and key not in keys and start <= covered[key]
                 and start < end < len(histories[key]) and prefill >= len(prompts[key])
                 and row["is_prefilling"] is (start < prefill),
                 f"diagnostic request range or phase differs at step {step}")
            keys.add(key)
            covered[key] = end
            token_ids.extend(histories[key][start:end])
            positions.extend(range(start, end))
            outputs[key] += int(end >= prefill)
        need(frame["step"] == step and 0 < frame["num_tokens"] == frame["padded_tokens"]
             == len(token_ids) <= 128 and token_ids == frame["token_ids"] and positions == frame["positions"],
             f"diagnostic token stream differs at step {step}")
        if step in SAMPLE_STEPS:
            for request_id in (REQUEST, SECOND_REQUEST):
                target_row(frame, request_id)
    need(sum(f["num_tokens"] for f in layout) == INPUT_TOKENS and sum(outputs.values()) == PREDICTIONS
         and all(len(prior_reference[key]) == outputs[key]
                 and all(type(token) is int and 0 <= token < VOCAB for token in prior_reference[key])
                 for key in prompts)
         and all(end == len(histories[key]) - 1 for key, end in covered.items()),
         "full replay totals or frozen histories differ")
    need(lineage["focus_request"] == REQUEST, "frozen step 395 origin differs")
    plan = load(folder / PLAN)
    expected_targets = {}
    for step in SAMPLE_STEPS:
        frame = layout[step]
        expected_targets[str(step)] = {}
        for request_id in (REQUEST, SECOND_REQUEST):
            index, row = target_row(frame, request_id)
            expected_targets[str(step)][request_id] = dict(row=index, start=row["start"], end=row["end"],
                                                           token=frame["token_ids"][index])
    page, slot = divmod(WRITE_POSITION, BLOCK_SIZE)
    need(plan["sample_steps"] == list(SAMPLE_STEPS)
         and plan["detailed_layers"] == list(DETAIL_LAYERS) and plan["targets"] == expected_targets
         and plan["sites"] == dict(
             request15=dict(id=REQUEST, layer=WRITE_LAYER, position=WRITE_POSITION, logical_page=page,
                            slot=slot, write_step=WRITE_STEP, read_step=READ_STEP),
             request16=dict(id=SECOND_REQUEST, layer=2),
         )
         and expected_targets[str(WRITE_STEP)][REQUEST]["start"] == WRITE_POSITION
         and expected_targets[str(READ_STEP)][REQUEST]["start"] == WRITE_POSITION + 1,
         "step 373 diagnostic window differs")
    return layout, requests, histories


def registration_rows(layout):
    """vLLM 在请求首次调度和每次抢占后恢复（prefill_len 改变）时注册采样状态。"""
    prior, found = {}, []
    for frame in layout:
        for row in frame["rows"]:
            if prior.get(row["request_id"]) != row["prefill_len"]:
                prior[row["request_id"]] = row["prefill_len"]
                found.append((frame["step"], row))
    return found


def verify_origin(folder, layout):
    origin = folder / ORIGIN_LAYOUT
    need(digest(origin) == ORIGIN_LAYOUT_SHA
         and list(islice(rows(origin), STEPS)) == layout,
         "the short trace differs from the sealed native long trace")


def verify_target_source(folder):
    spec = util.find_spec("vllm")
    need(spec is not None and spec.origin is not None, "installed vLLM unavailable")
    root = Path(spec.origin).parent
    for relative, expected in load(folder / SOURCE).items():
        need(digest(root / relative) == expected, f"diagnostic hook source differs: {relative}")


def reference_drain(schedule, layout):
    expected = {row["request_id"]: row["end"] for row in layout[-1]["rows"]}
    need(schedule.step == STEPS and schedule.covered_end == expected
         and set(expected) == set(schedule.prompts) and not schedule.pending_finished
         and sum(map(len, schedule.predicted.values())) == PREDICTIONS,
         "reference prefix did not finish the frozen sequence")
    drain = schedule.scheduler_output.make_empty()
    drain.finished_req_ids = set(expected)
    return drain
