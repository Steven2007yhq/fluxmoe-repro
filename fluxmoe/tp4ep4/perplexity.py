"""表 7：Mixtral 在 WikiText-2-Raw-v1 test 上的滑窗困惑度，vLLM 全驻留与 FluxMoE 两臂共用此入口。

按论文附录 C：test split 全部条目以 "\\n\\n" 拼接，用模型原生 tokenizer 整体编码，不加 BOS/EOS；窗口 2048、步长 512，
重叠部分只作上下文，每窗只给新进入的 token 计分；每窗独立处理，batch 1，不复用 KV，不开前缀缓存。
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

WINDOW, STRIDE, SEED = 2048, 512, 27415


def windows(n):
    """返回每窗 (begin, end, first_scored)；首窗的位置 0 没有上下文，不计分。"""
    rows, previous = [], 0
    for begin in range(0, n, STRIDE):
        end = min(begin + WINDOW, n)
        rows.append((begin, end, max(previous, begin + 1)))
        previous = end
        if end == n:
            return rows


def token_ids(dataset, checkpoint):
    from transformers import AutoTokenizer
    texts = json.loads(Path(dataset).read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    ids = tokenizer("\n\n".join(texts), add_special_tokens=False)["input_ids"]
    return ids, type(tokenizer).__name__


def engine(arm, checkpoint):
    from vllm import LLM
    return LLM(model=checkpoint, tokenizer=checkpoint, dtype="bfloat16", seed=SEED,
               tensor_parallel_size=4, pipeline_parallel_size=1, enable_expert_parallel=True,
               expert_placement_strategy="linear", distributed_executor_backend="mp",
               enforce_eager=True, compilation_config=dict(mode=0, cudagraph_mode="NONE"),
               attention_config=dict(backend="TRITON_ATTN"), kernel_config=dict(moe_backend="triton"),
               max_model_len=2 * WINDOW, max_num_seqs=1, max_num_batched_tokens=2 * WINDOW,
               enable_prefix_caching=False, kv_cache_memory_bytes=2 * 2**30, gpu_memory_utilization=0.9,
               block_size=16, async_scheduling=False, disable_log_stats=True,
               load_format="fluxmoe_tp4ep4" if arm == "fluxmoe" else "safetensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("vllm", "fluxmoe"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import numpy
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    args.output.mkdir(parents=True)
    ids, tokenizer_class = token_ids(args.dataset, args.checkpoint)
    plan = windows(len(ids))
    started = time.time()
    llm = engine(args.arm, args.checkpoint)
    loaded = time.time()
    sampling = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, detokenize=False)
    outputs = llm.generate([TokensPrompt(prompt_token_ids=ids[b:e]) for b, e, _ in plan], sampling, use_tqdm=False)
    finished = time.time()
    scored = []
    for (begin, end, first), output in zip(plan, outputs):
        if output.prompt_token_ids != ids[begin:end] or len(output.prompt_logprobs) != end - begin:
            raise RuntimeError(f"window {begin}:{end} prompt or prompt logprobs differ")
        scored.extend(output.prompt_logprobs[p - begin][ids[p]].logprob for p in range(first, end))
    logprobs = numpy.asarray(scored, dtype=numpy.float32)
    numpy.save(args.output / "scored_logprobs.npy", logprobs)
    nll = -math.fsum(map(float, logprobs))
    ids_bytes = numpy.asarray(ids, dtype=numpy.int32).tobytes()
    result = dict(arm=args.arm, tokenizer=tokenizer_class, tokens=len(ids), token_ids_sha256=hashlib.sha256(ids_bytes).hexdigest(),
                  scored_tokens=len(scored), windows=len(plan), window=WINDOW, stride=STRIDE,
                  nll_sum=nll, perplexity=math.exp(nll / len(scored)),
                  scored_logprobs_sha256=hashlib.sha256(logprobs.tobytes()).hexdigest(),
                  load_seconds=loaded - started, eval_seconds=finished - loaded, seed=SEED,
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ in ("__main__", "__mp_main__") and os.environ.get("FLUXMOE_TP4EP4") == "1":
    from fluxmoe.tp4ep4.loader import register_tp4ep4_loader
    register_tp4ep4_loader()
if __name__ == "__main__":
    main()
