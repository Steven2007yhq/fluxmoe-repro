"""Normalize the full resident replay with the verified native EOS/min_tokens policy."""

import json

from fluxmoe.tp2pp1.pp1_long_batch import SAMPLING
from fluxmoe.tp2pp1.pp1_long_driver import require
from fluxmoe.ref4.ref4_lineage import bound_json


def expected_policy(contract):
    return dict(SAMPLING, seed=27415, detokenize=False,
                renderer_eos_token_id=contract["renderer_eos_token_id"], eos_token_id=None,
                stop_token_ids=[], all_stop_token_ids=contract["min_tokens_stop_token_ids"],
                generation_config_sha256=contract["generation_config_sha256"])


def sampler_fields(sampling):
    return dict({name: getattr(sampling, name) for name in SAMPLING},
                seed=sampling.seed, detokenize=sampling.detokenize, eos_token_id=sampling.eos_token_id,
                stop_token_ids=list(sampling.stop_token_ids), all_stop_token_ids=sorted(sampling.all_stop_token_ids))


def require_sampler_fields(sampling, policy):
    fields = sampler_fields(sampling)
    require(all(fields[name] == policy[name] for name in fields)
            and not sampling.allowed_token_ids and not sampling.logit_bias and sampling.structured_outputs is None,
            "reference sampler fields differ from native H/B EOS/min_tokens policy")


def build_sampling(sampling_cls, renderer, checkpoint, contract):
    eos = renderer.get_eos_token_id()
    policy = expected_policy(contract)
    require(eos == policy["renderer_eos_token_id"], "renderer EOS differs from completed H/B")
    generation = bound_json(checkpoint / "generation_config.json",
                            policy["generation_config_sha256"], "checkpoint generation configuration")
    sampling = sampling_cls(**SAMPLING, seed=policy["seed"], detokenize=policy["detokenize"])
    sampling.update_from_generation_config(generation, eos)
    require_sampler_fields(sampling, policy)
    return sampling, policy


def expected_registration(step, request_id, prompt_len, prefill_len, input_position, policy):
    return dict(step=step, request_id=request_id, prompt_len=prompt_len, prefill_len=prefill_len,
                input_position=input_position, min_len=prompt_len + policy["min_tokens"],
                all_stop_token_ids=policy["all_stop_token_ids"], num_stop_token_ids=len(policy["all_stop_token_ids"]),
                use_logit_bias=True, restore_when_all_masked=False, num_logit_bias=0, num_allowed_token_ids=0)


def expected_registrations(layout, requests, anchors, policy):
    prompt_lens = {row["request_id"]: len(row["prompt_token_ids"]) for row in requests}
    prior_prefill, records, restarts = {}, [], set()
    for frame in layout:
        for row in frame["rows"]:
            rid, prefill = row["request_id"], row["prefill_len"]
            if prior_prefill.get(rid) == prefill:
                continue
            prompt_len = prompt_lens[rid]
            if rid in prior_prefill:
                require(prefill > prior_prefill[rid], "restored prefill extent must increase")
                restarts.add((frame["step"], rid, row["start"]))
            else:
                require(prefill == prompt_len and row["start"] == 0, "initial sampler registration differs")
            records.append(expected_registration(frame["step"], rid, prompt_len, prefill, row["start"], policy))
            prior_prefill[rid] = prefill
    require(len(prior_prefill) == len(requests) == 32 and len(records) == 49 and len(restarts) == 17
            and restarts == {(row["step"], row["request_id"], row["input_position"]) for row in anchors},
            "native sampler registration schedule does not match the 17 restore anchors")
    return records


def record_registrations(runner, scheduled, frame, prompts, policy, records):
    """Observe the pinned native registration's CPU state before forward."""
    if not runner.is_last_pp_rank or not scheduled:
        return
    state = runner.sampler.logit_bias_state
    planned = {row["request_id"]: row for row in frame["rows"]}
    for req in scheduled:
        rid = req.req_id
        row = planned[rid]
        prompt_len = len(prompts[rid])
        require_sampler_fields(req.sampling_params, policy)
        require(req.prompt_len == prompt_len and req.num_computed_tokens == row["start"]
                and len(req.prefill_token_ids) == row["prefill_len"]
                and list(req.prompt_token_ids) == list(prompts[rid]),
                f"actual prompt or prefill extent differs for {rid}")
        idx = runner.req_states.req_id_to_index[rid]
        actual = dict(
            step=frame["step"], request_id=rid, prompt_len=req.prompt_len, prefill_len=len(req.prefill_token_ids),
            input_position=req.num_computed_tokens, min_len=int(state.min_lens.np[idx]),
            all_stop_token_ids=sorted(req.sampling_params.all_stop_token_ids),
            num_stop_token_ids=int(state.num_stop_token_ids.np[idx]),
            use_logit_bias=bool(state.use_logit_bias[idx]),
            restore_when_all_masked=bool(state.restore_when_all_masked.np[idx]),
            num_logit_bias=int(state.num_logit_bias.np[idx]),
            num_allowed_token_ids=int(state.num_allowed_token_ids.np[idx]),
        )
        expected = expected_registration(frame["step"], rid, prompt_len, row["prefill_len"], row["start"], policy)
        key = (frame["step"], rid)
        require(key not in records and len(records) < 49 and actual == expected,
                f"native min_tokens registration differs at step {frame['step']} for {rid}")
        records[key] = actual


def verify_registrations(layout_path, requests, anchors, policy, captures, fences):
    with layout_path.open() as stream:
        expected = expected_registrations(map(json.loads, stream), requests, anchors, policy)
    by_rank = {row["rank"]: row for row in captures}
    require(len(captures) == 4 and set(by_rank) == {0, 1, 2, 3},
            "reference sampler receipts do not cover four ranks")
    counts = []
    for fence in fences:
        row = by_rank[fence["rank"]]
        actual = row["sampler_registrations"]
        require(all(row[key] == fence[key] for key in ("pid", "uuid", "pp_rank", "tp_rank", "ep_rank", "device_index"))
                and actual == (expected if fence["pp_rank"] == 1 else []),
                f"original rank or native sampler registration differs on rank {fence['rank']}")
        counts.append(len(actual))
    return counts


