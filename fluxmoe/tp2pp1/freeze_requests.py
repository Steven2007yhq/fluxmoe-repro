"""冻结 Mixtral 离线负载的 ShareGPT 请求清单：N 条请求、每条固定输出 L 个 token。

从 ShareGPT 每条对话的首轮人类发言中，按固定种子的 SHA256 序取候选，再按 prompt token 数分层抽取。
各层名额为首点 32 条时的 10/14/7/1 乘以 N/32；同一种子下层内按同一顺序取前若干条，所以 N 条清单包含
所有更小 N 的清单的 prompt。N=32、L=4096 时与首点的 REQUEST_MANIFEST.json 逐字节相同。
用法：python -m fluxmoe.tp2pp1.freeze_requests N L SOURCE_DIR OUT [--verify]
SOURCE_DIR 含 inputs/ShareGPT_V3_unfiltered_cleaned_split.json、SHAREGPT_SOURCE_API.json 与 tokenizer-tool/deps。
"""
import argparse
import hashlib
import heapq
import json
import statistics
import sys
from pathlib import Path


TOKENIZER = Path("/run/media/steve/Lenovo/FluxMoE论文复现/results/mixtral_full_acquire_20261031/package/pinned")
DATASET_FILE = "ShareGPT_V3_unfiltered_cleaned_split.json"
DATASET_ID = "anon8231489123/ShareGPT_Vicuna_unfiltered"
REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
DATASET_SHA = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
DATASET_BYTES = 672837942
MODEL_REVISION = "eba92302a2861cdc0098cc54bc9f17cb2c47eb61"
TOKENIZER_FILES = {
    "tokenizer.json": "11c08db21487c885d8c792180f0be237f6a261b89a46f128a6a80a3aa4bd1720",
    "tokenizer_config.json": "475361439e5c012de9dffdedc416a66a50f1a29f7aa80b375ba014fb13d6bb8a",
}
SEED = "M-A40-P32-L4096-HB-ShareGPT-v1"
BINS = ((16, 31, 10), (32, 63, 14), (64, 95, 7), (128, 192, 1))
CHUNK = 2**20
RESERVOIR = 4096


def need(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def request_id(count, ordinal):
    return f"sharegpt-p{count}-{ordinal:0{max(2, len(str(count - 1)))}d}"


def array_rows(stream):
    decoder = json.JSONDecoder()
    buffer = stream.read(CHUNK)
    position = 0

    def nonspace():
        nonlocal buffer, position
        while True:
            while position < len(buffer) and buffer[position].isspace():
                position += 1
            if position < len(buffer):
                return buffer[position]
            buffer = stream.read(CHUNK)
            position = 0
            if not buffer:
                return ""

    need(nonspace() == "[", "dataset is not a JSON array")
    position += 1
    first = True
    while (char := nonspace()) != "]":
        need(char and (first or char == ","), "missing JSON array separator")
        if not first:
            position += 1
            need(nonspace() == "{", "dataset record missing after separator")
        else:
            need(char == "{", "dataset record is not an object")
        first = False
        while True:
            try:
                row, stop = decoder.raw_decode(buffer, position)
                break
            except json.JSONDecodeError:
                tail = buffer[position:]
                chunk = stream.read(CHUNK)
                need(chunk and len(tail) + len(chunk) <= 16 * CHUNK, "unparseable or oversized dataset record")
                buffer, position = tail + chunk, 0
        position = stop
        yield row
    position += 1
    need(not nonspace(), "unexpected data after dataset array")


def ranked_candidates(source):
    heap = []
    scanned = eligible = 0
    with source.open(encoding="utf-8") as stream:
        for row_index, row in enumerate(array_rows(stream)):
            scanned += 1
            turns = row.get("conversations")
            if not isinstance(turns, list) or len(turns) < 2:
                continue
            if turns[0].get("from") != "human" or turns[1].get("from") != "gpt":
                continue
            text = turns[0].get("value")
            if not isinstance(text, str):
                continue
            text = text.strip()
            if not text or len(text) > 8192:
                continue
            eligible += 1
            raw_sha = digest(text)
            row_id = row.get("id")
            row_id = row_id if isinstance(row_id, str) and len(row_id) <= 256 else str(row_index)
            score = int(digest(f"{SEED}:{row_index}:{row_id}:{raw_sha}"), 16)
            record = (-score, row_index, row_id, raw_sha, text)
            if len(heap) < RESERVOIR:
                heapq.heappush(heap, record)
            elif record > heap[0]:
                heapq.heapreplace(heap, record)
    return sorted(heap, reverse=True), scanned, eligible


def freeze(count, output_tokens, root):
    import jinja2
    import tokenizers

    need(count % 32 == 0, "request count must be a multiple of 32")
    bins = [(low, high, wanted * count // 32) for low, high, wanted in BINS]
    need(tokenizers.__version__ == "0.23.2" and jinja2.__version__ == "3.1.6", "target tokenizer tool versions differ")
    need(all(sha(TOKENIZER / name) == expected for name, expected in TOKENIZER_FILES.items()),
         "pinned model tokenizer bytes differ")
    source = root / "inputs" / DATASET_FILE
    need(source.stat().st_size == DATASET_BYTES and sha(source) == DATASET_SHA, "pinned ShareGPT source bytes differ")
    api = json.loads((root / "SHAREGPT_SOURCE_API.json").read_bytes())
    need(api["id"] == DATASET_ID and api["sha"] == REVISION, "pinned source API revision differs")
    record, = [row for row in api["siblings"] if row["rfilename"] == DATASET_FILE]
    need(record["size"] == DATASET_BYTES and record["lfs"]["sha256"] == DATASET_SHA, "source LFS binding differs")
    cfg = json.loads((TOKENIZER / "tokenizer_config.json").read_bytes())
    template = cfg["chat_template"]
    need(isinstance(template, str) and template, "missing pinned Mixtral chat template")

    def reject(message):
        raise ValueError(message)

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, undefined=jinja2.StrictUndefined)
    env.globals["raise_exception"] = reject
    render = env.from_string(template)
    tokenizer = tokenizers.Tokenizer.from_file(str(TOKENIZER / "tokenizer.json"))

    def text_token(name):
        value = cfg[name]
        return value if isinstance(value, str) else value["content"]

    ranked, scanned, eligible = ranked_candidates(source)
    selected = []
    seen = set()
    counts = [0] * len(bins)
    for neg_score, index, row_id, raw_sha, text in ranked:
        if raw_sha in seen:
            continue
        rendered = render.render(messages=[{"role": "user", "content": text}], bos_token=text_token("bos_token"),
                                 eos_token=text_token("eos_token"), add_generation_prompt=True)
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        need(ids and ids[0] == 1 and all(type(token) is int and 0 <= token < 32000 for token in ids),
             "pinned Mixtral BOS or vocabulary differs")
        for slot, (low, high, wanted) in enumerate(bins):
            if low <= len(ids) <= high and counts[slot] < wanted:
                selected.append(dict(source_row=index, source_id=row_id, source_prompt_sha256=raw_sha,
                                     selection_rank=f"{-neg_score:064x}", prompt_token_ids=ids,
                                     prompt_tokens=len(ids), prompt_sha256=digest(json.dumps(ids, separators=(",", ":")))))
                seen.add(raw_sha)
                counts[slot] += 1
                break
        if len(selected) == count:
            break
    need(counts == [wanted for _, _, wanted in bins], "insufficient distinct prompts for predeclared bins")
    need(len({row["prompt_sha256"] for row in selected}) == count, "duplicate tokenized request")
    requests = [dict(ordinal=i, request_id=request_id(count, i), output_tokens=output_tokens, **row)
                for i, row in enumerate(selected)]
    lengths = [r["prompt_tokens"] for r in requests]
    blocks = sum((length + output_tokens + 15) // 16 for length in lengths)
    return dict(schema=1, experiment=f"M-A40-P{count}-L{output_tokens}-HB", purpose="offline Mixtral ShareGPT reconstruction",
                dataset=dict(id=DATASET_ID, revision=REVISION, filename=DATASET_FILE, bytes=DATASET_BYTES, sha256=DATASET_SHA,
                             url=f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/{DATASET_FILE}"),
                tokenizer=dict(model="mistralai/Mixtral-8x7B-Instruct-v0.1", model_revision=MODEL_REVISION, files=TOKENIZER_FILES,
                               tokenizers=tokenizers.__version__, jinja2=jinja2.__version__,
                               chat_template_sha256=digest(template), add_special_tokens=False),
                selection=dict(seed=SEED, source_rows_scanned=scanned, first_turn_rows_eligible=eligible,
                               candidate_reservoir=RESERVOIR, record_bound_bytes=16 * CHUNK,
                               method="seeded SHA256 order, first human turn with assistant reply, token-length strata",
                               bins=[dict(min_tokens=a, max_tokens=b, requests=n) for a, b, n in bins]),
                all_requests_available_initially=True, request_count=count, output_tokens_per_request=output_tokens,
                total_output_tokens=count * output_tokens,
                prompt_length=dict(min=min(lengths), max=max(lengths), mean=statistics.mean(lengths),
                                   total=sum(lengths), ordered=lengths),
                kv_full_history=dict(logical_blocks_per_rank=blocks, block_tokens=16, bytes_per_block_per_rank=2**20,
                                     total_payload_bytes_two_ranks=2 * blocks * 2**20),
                requests=requests, formal_performance_allowed=False, full_model_audit_passed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", type=int)
    parser.add_argument("output_tokens", type=int)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true", help="重算并要求与 OUT 逐字节相同")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source / "tokenizer-tool/deps"))
    result = freeze(args.count, args.output_tokens, args.source)
    content = (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if args.verify:
        need(args.out.read_bytes() == content, "request manifest recomputation differs")
    else:
        with args.out.open("xb") as stream:
            stream.write(content)
    print(json.dumps(dict(requests=len(result["requests"]), prompt_length={k: v for k, v in result["prompt_length"].items() if k != "ordered"},
                          kv_full_history=result["kv_full_history"], manifest_sha256=hashlib.sha256(content).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
