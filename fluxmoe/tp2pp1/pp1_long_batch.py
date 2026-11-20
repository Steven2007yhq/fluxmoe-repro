"""Native V2 engine admission and output accounting for the frozen long batch."""

from hashlib import sha256
import json
import re
import time
from pathlib import Path

from fluxmoe.tp2pp1.freeze_requests import request_id
from fluxmoe.tp2pp1.pp1_long_config import CONTEXT_TOKENS, need, object_sha, workload_name


VOCAB_SIZE = 32000
SAMPLING = {
    "temperature": 0.0,
    "ignore_eos": True,
    "min_tokens": CONTEXT_TOKENS,
    "max_tokens": CONTEXT_TOKENS,
    "n": 1,
    "skip_reading_prefix_cache": False,
}


def _token_ids(tokens):
    return all(type(token) is int and 0 <= token < VOCAB_SIZE for token in tokens)


def load_frozen_requests(path, expected_sha256):
    """读冻结的请求清单；请求数与每条输出长度取自清单本身，由清单哈希绑定。"""
    data = Path(path).read_bytes()
    need(sha256(data).hexdigest() == expected_sha256, "frozen long request manifest hash differs")
    manifest = json.loads(data)
    rows = manifest["requests"]
    count, output_tokens = manifest["request_count"], manifest["output_tokens_per_request"]
    need(manifest["experiment"] == workload_name(count, output_tokens) and manifest["all_requests_available_initially"] is True
         and count == len(rows) and manifest["total_output_tokens"] == count * output_tokens,
         "frozen long batch shape differs")
    for ordinal, row in enumerate(rows):
        tokens = row["prompt_token_ids"]
        need(row["ordinal"] == ordinal and row["request_id"] == request_id(count, ordinal)
             and row["output_tokens"] == output_tokens and 0 < len(tokens) == row["prompt_tokens"]
             and _token_ids(tokens) and row["prompt_sha256"] == object_sha(tokens),
             "frozen long request identity or prompt tokens differ")
    return rows


def _abort_owned(engine, processor, external_ids, original):
    owned = sorted(internal_id for internal_id, state in processor.request_states.items()
                   if state.external_req_id in external_ids)
    if owned:
        try:
            engine.abort_request(owned, internal=True)
        except BaseException as error:
            original.add_note("owned batch abort failed: " + repr(error))


def _admit(engine, scheduler_core, frozen, sampling, namespace, on_admitted):
    processor = engine.output_processor
    need(not engine.has_unfinished_requests() and not processor.request_states,
         "long batch requires a drained, dedicated engine")
    core = scheduler_core
    paused = False
    rows = []
    submitted = set()
    arrival = time.time()
    try:
        core.pause_scheduler("keep", False)
        paused = True
        need(core.is_scheduler_paused() is True, "long admission scheduler pause not observed")
        for frozen_row in frozen:
            external = f'{namespace}.{frozen_row["request_id"]}'
            tokens = frozen_row["prompt_token_ids"]
            salt = sha256(external.encode("ascii")).hexdigest()
            prompt = {"type": "token", "prompt_token_ids": list(tokens), "cache_salt": salt}
            submitted.add(external)
            internal = engine.add_request(external, prompt, sampling, arrival_time=arrival)
            need(list(processor.external_req_ids[external]) == [internal], "long request ID binding differs")
            state = processor.request_states[internal]
            need(state.external_req_id == external and state.prompt_token_ids == tokens,
                 "admitted long prompt or identity differs")
            rows.append({
                "ordinal": frozen_row["ordinal"],
                "external_id": external,
                "internal_id": internal,
                "cache_salt": salt,
                "prompt_sha256": frozen_row["prompt_sha256"],
            })
        need(set(processor.request_states) == {row["internal_id"] for row in rows}
             and core.is_scheduler_paused() is True,
             "unowned request or premature dispatch during long admission")
        on_admitted(rows)
        released_ns = time.monotonic_ns()
        core.resume_scheduler()
    except BaseException as original:
        _abort_owned(engine, processor, submitted, original)
        if paused:
            try:
                if core.is_scheduler_paused():
                    core.resume_scheduler()
            except BaseException as error:
                original.add_note("scheduler resume after failed admission: " + repr(error))
        raise
    return rows, arrival, released_ns


def run_frozen_batch(engine, scheduler_core, sampling, manifest_path, manifest_sha256, namespace,
                     on_admitted, on_completed, check_resources):
    """Return client-visible times and tokens. The caller owns device completion fences."""
    need(re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", namespace) is not None, "invalid long request namespace")
    frozen = load_frozen_requests(manifest_path, manifest_sha256)
    output_tokens = frozen[0]["output_tokens"]
    expected = dict(SAMPLING, min_tokens=output_tokens, max_tokens=output_tokens)
    need(all(getattr(sampling, key) == value for key, value in expected.items())
         and sampling.ignore_eos is True and sampling.skip_reading_prefix_cache is False
         and sampling.output_kind.name == "DELTA" and not sampling.trace_decode_token_ids,
         "long sampling differs or incremental token outputs were not requested")
    check_resources()
    admitted, arrival, released_ns = _admit(engine, scheduler_core, frozen, sampling, namespace, on_admitted)
    progress = {
        row["external_id"]: dict(row, token_ids=[], first_token_ns=None, last_token_ns=None, finished_ns=None)
        for row in admitted
    }
    try:
        while engine.has_unfinished_requests():
            check_resources()
            outputs = engine.step()
            observed_ns = time.monotonic_ns()
            for output in outputs:
                need(output.request_id in progress, "unexpected request in long output")
                row = progress[output.request_id]
                need(row["finished_ns"] is None, "unexpected output after long request completion")
                prompt = frozen[row["ordinal"]]["prompt_token_ids"]
                need(output.prompt_token_ids is None or output.prompt_token_ids == prompt,
                     "long returned prompt differs")
                if not output.outputs and not output.finished:
                    continue
                need(len(output.outputs) == 1 and output.outputs[0].index == 0, "long output sequence differs")
                completion = output.outputs[0]
                new_tokens = completion.token_ids
                tokens = row["token_ids"]
                need(len(tokens) + len(new_tokens) <= output_tokens and _token_ids(new_tokens),
                     "long output exceeds bounds or has invalid tokens")
                if new_tokens:
                    if not tokens:
                        row["first_token_ns"] = observed_ns
                    row["last_token_ns"] = observed_ns
                    tokens.extend(new_tokens)
                if output.finished:
                    need(len(tokens) == output_tokens and completion.finish_reason == "length"
                         and completion.stop_reason is None,
                         "long request ended before its fixed token limit or with a non-length reason")
                    row["finished_ns"] = observed_ns
                    on_completed(row)
        need(not engine.output_processor.request_states and all(row["finished_ns"] is not None
             for row in progress.values()), "long output did not drain all requests")
    except BaseException as original:
        _abort_owned(engine, engine.output_processor, progress, original)
        raise
    return {
        "manifest_sha256": manifest_sha256,
        "namespace": namespace,
        "arrival_unix_seconds": arrival,
        "service_start_monotonic_ns": released_ns,
        "last_request_completion_monotonic_ns": max(row["finished_ns"] for row in progress.values()),
        "successful_output_tokens": len(frozen) * output_tokens,
        "requests": list(progress.values()),
    }
