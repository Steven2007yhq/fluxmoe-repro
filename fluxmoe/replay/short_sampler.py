"""Record the actual vLLM EOS/min_tokens policy on both short replay arms."""

from importlib import util
from pathlib import Path

from fluxmoe.ref4.ref4_sampling import expected_policy, record_registrations
from fluxmoe.replay.short_replay_protocol import digest, need, origin


def verify_installed_sampler(inputs):
    expected = origin(inputs)["target_sampler_sha256"]
    spec = util.find_spec("vllm")
    need(spec is not None and spec.origin is not None, "installed vLLM sampler source is unavailable")
    root = Path(spec.origin).parent
    actual = {name: digest(root / name) for name in expected}
    need(actual == expected, "actual vLLM sampler source differs from verified EOS alignment")
    return actual


def verify_checkpoint(inputs, checkpoint):
    contract = origin(inputs)
    expected = contract["checkpoint"]
    # Device and inode can change after a remount. Compare the full content inventory.
    fields = ("model", "revision", "manifest_sha256")
    contents = lambda files: {name: (r["bytes"], r["sha256"]) for name, r in files.items()}
    need(all(checkpoint[k] == expected[k] for k in fields)
         and contents(checkpoint["files"]) == contents(expected["files"]),
         "full checkpoint content inventory differs from the original H/B and reference")


def policy_from(inputs):
    return expected_policy(origin(Path(inputs)))


def observe(capture, scheduled):
    # Requests on B carry the original engine's internal IDs.
    if not capture.runner.is_last_pp_rank or not scheduled:
        return
    from types import SimpleNamespace

    from fluxmoe.ref4.ref4_sampling import require_sampler_fields

    frame = capture.plan[capture.step]
    planned = {row["request_id"]: row for row in frame["rows"]}
    remapped = []
    indices = {}
    for req in scheduled:
        rid = capture.id_map[req.req_id]
        require_sampler_fields(req.sampling_params, capture.sampler_policy)
        indices[rid] = capture.runner.req_states.req_id_to_index[req.req_id]
        remapped.append(SimpleNamespace(req_id=rid, prompt_len=req.prompt_len,
                       prefill_token_ids=req.prefill_token_ids, prompt_token_ids=req.prompt_token_ids,
                       num_computed_tokens=req.num_computed_tokens, sampling_params=req.sampling_params))
    runner = SimpleNamespace(is_last_pp_rank=True, sampler=capture.runner.sampler,
                             req_states=SimpleNamespace(req_id_to_index=indices))
    record_registrations(runner, remapped, frame, capture.prompts, capture.sampler_policy,
                         capture.sampler_registrations)
