"""Build native V2 scheduler messages from the frozen, common H/B InputBatch."""

BLOCK_SIZE = 16
OUTPUT_TOKENS = 4096
RESIDENT_BLOCKS = 10240


def need(condition, detail):
    if not condition:
        raise ValueError(detail)


def resident_blocks(histories):
    next_block = 1  # vLLM's null block is excluded.
    blocks = {}
    for request, tokens in histories.items():
        count = (len(tokens) + BLOCK_SIZE - 1) // BLOCK_SIZE
        blocks[request] = list(range(next_block, next_block + count))
        next_block += count
    need(next_block <= RESIDENT_BLOCKS, "resident full histories exceed the 5 GiB budget")
    return blocks


class ReplaySchedule:
    def __init__(self, requests, histories, sampling, new_request, cached_request, scheduler_output):
        self.prompts = {row["request_id"]: row["prompt_token_ids"] for row in requests}
        need(list(histories) == list(self.prompts)
             and all(history[:len(self.prompts[key])] == self.prompts[key]
                     and len(history) == len(self.prompts[key]) + OUTPUT_TOKENS
                     for key, history in histories.items()), "replay histories differ from frozen prompts")
        self.histories = histories
        self.blocks = resident_blocks(histories)
        self.sampling = sampling
        self.new_request = new_request
        self.cached_request = cached_request
        self.scheduler_output = scheduler_output
        self.prefill_lengths = {}
        self.covered_end = {}
        self.predicted = {key: [] for key in self.prompts}
        self.pending_finished = set()
        self.step = 0

    def make(self, layout):
        need(layout["step"] == self.step and layout["num_tokens"] == layout["padded_tokens"],
             "replay step index or eager padding differs")
        new, cached, positions = [], [], []
        counts = {}
        finished = self.pending_finished
        self.pending_finished = set()
        for row in layout["rows"]:
            rid = row["request_id"]
            start, end, prefill = row["start"], row["end"], row["prefill_len"]
            history = self.histories[rid]
            need(rid not in counts and rid not in finished and 0 <= start < end < len(history)
                 and start <= self.covered_end.get(rid, 0)
                 and len(self.prompts[rid]) <= prefill < len(history)
                 and row["is_prefilling"] is (start < prefill),
                 f"replay sequence has a gap, duplicate, or invalid phase for {rid}")
            self.covered_end[rid] = max(self.covered_end.get(rid, 0), end)
            counts[rid] = end - start
            if self.prefill_lengths.get(rid) != prefill:
                new.append(self.new_request(
                    req_id=rid, prompt_token_ids=self.prompts[rid], mm_features=[],
                    sampling_params=self.sampling, pooling_params=None,
                    block_ids=(self.blocks[rid],), num_computed_tokens=start,
                    lora_request=None, prefill_token_ids=history[:prefill],
                ))
                self.prefill_lengths[rid] = prefill
            else:
                cached.append(rid)
                positions.append(start)
            if end == len(history) - 1:
                self.pending_finished.add(rid)
        need(0 < sum(counts.values()) == layout["num_tokens"] <= 128, "invalid replay batch extent")
        self.step += 1
        return self.scheduler_output(
            scheduled_new_reqs=new,
            scheduled_cached_reqs=self.cached_request(
                req_ids=cached, resumed_req_ids=set(), new_token_ids=[], all_token_ids={},
                new_block_ids=[None] * len(cached), num_computed_tokens=positions,
                num_output_tokens=[len(self.predicted[key]) for key in cached],
            ),
            num_scheduled_tokens=counts, total_num_scheduled_tokens=layout["num_tokens"],
            scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0], finished_req_ids=finished, free_encoder_mm_hashes=[],
        )

    def observe(self, layout, output):
        rows = layout["rows"]
        need(output.req_ids == [row["request_id"] for row in rows], "native sampler request order differs")
        for row, ids in zip(rows,output.sampled_token_ids,strict=True):
            key = row["request_id"]
            if row["end"] < row["prefill_len"]:
                need(not ids, "native sampler emitted an incomplete-prefill token")
                continue
            index = row["end"] - len(self.prompts[key])
            received = self.predicted[key]
            need(index == len(received) and len(ids) == 1
                 and type(ids[0]) is int and 0 <= ids[0] < 32000,
                 "native resident sampler output ordinal differs")
            received.append(ids[0])

    def finish(self):
        need(all(len(self.predicted[key]) == OUTPUT_TOKENS and self.covered_end[key] == len(tokens)-1
                 for key,tokens in self.histories.items()), "incomplete reference decode history")
        final = self.scheduler_output.make_empty()
        final.finished_req_ids = self.pending_finished
        return final
