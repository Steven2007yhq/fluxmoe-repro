"""All-stage synchronous KV diagnostics, never an inference timing path.

The CPU history oracle retains the original attention K/V inputs, rather than
reconstructing its reference from the cache being tested. Only initialized slots
are read. Install on all eight rank-local attention layers in TP1/PP4/EP1.
"""
from __future__ import annotations

import copy
import math
import re
import os
import hashlib
from pathlib import Path
from typing import Any

from .kv_observer import KVObserver
from .bf16_attention_reference import REFERENCE, history_attention, launch_plan


class KVHistoryObserver(KVObserver):
    def __init__(self, layer: Any) -> None:
        self.expected_slots: dict[int, Any] = {}
        self.reference_samples: dict[str, Any] = {}
        super().__init__(layer)
        self.data.update(
            scope="all rank-local attention layers; exact assigned writes and independent original-input history",
            history_oracle="retained original BF16 K/V inputs, not the cache being tested",
            history_value_checks=0, history_value_failures=0,
            nonfinite_attention_checks=0,
            attention_reference=REFERENCE, fp32_sdpa_diagnostic_failures=0,
            max_fp32_sdpa_abs_error=0.0,
        )

    def before(self, layer: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        super().before(layer, args, kwargs)
        current = self.pending
        if current is None:
            return
        from vllm.forward_context import get_forward_context
        metadata = get_forward_context().attn_metadata[layer.layer_name]
        if os.environ.get('VLLM_BATCH_INVARIANT', '0') not in ('0', '1'):
            raise ValueError('unknown batch invariance setting')
        current['reference_plan'] = launch_plan(metadata,
            batch_invariant=os.environ.get('VLLM_BATCH_INVARIANT','0')=='1',
            use_td=getattr(layer.impl,'use_td',False))
        starts, lengths, slots = current['query_starts'], current['seq_lens'], current['slots']
        if (not starts or starts[0] != 0 or starts[-1] != len(slots)
                or any(a > b for a, b in zip(starts, starts[1:]))
                or any(query < 0 or query > length for query, length in
                       zip((b-a for a, b in zip(starts, starts[1:])), lengths))):
            raise ValueError('invalid actual-token/query/history metadata')
        capacity = layer.kv_cache.shape[0] * layer.kv_cache.shape[2]
        if any(type(slot) is not int or slot < 0 or slot >= capacity for slot in slots):
            raise ValueError('actual-token slot is missing or out of cache bounds')
        if len(set(slots)) != len(slots):
            raise ValueError('distinct actual tokens alias the same KV slot')

    def after(self, layer: Any, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
        import torch
        import torch.nn.functional as functional

        current, self.pending = self.pending, None
        if current is None:
            return
        cache = layer.kv_cache
        _, _, block_size, _ = cache.shape
        starts, lengths, slots = current['query_starts'], current['seq_lens'], current['slots']
        query_lengths = [b-a for a, b in zip(starts, starts[1:])]
        self.data['prefill_forwards'] += int(any(q > 1 for q in query_lengths))
        self.data['decode_forwards'] += int(any(q == 1 and length > 1 for q, length in zip(query_lengths, lengths)))
        self.data['chunked_prefill_forwards'] += int(any(1 < q < length for q, length in zip(query_lengths, lengths)))

        def read_slots(ids):
            blocks = torch.tensor([slot // block_size for slot in ids], device=cache.device)
            offsets = torch.tensor([slot % block_size for slot in ids], device=cache.device)
            return cache[blocks, :, offsets, :].cpu()

        expected = torch.cat((current['key'][:len(slots)], current['value'][:len(slots)]), dim=-1)
        if expected.dtype != torch.bfloat16:
            raise ValueError('only BF16 attention inputs supported')
        if slots:
            actual = read_slots(slots)
            matched = (actual.view(torch.uint16) == expected.view(torch.uint16)).flatten(1).all(dim=1)
            self.data['cache_write_checks'] += len(slots)
            self.data['cache_write_failures'] += int((~matched).sum().item())
        self.data['rewritten_slots'] += sum(slot in self.expected_slots for slot in slots)
        # Capture ORIGINAL inputs, even if the device wrote the wrong values.
        for index, slot in enumerate(slots):
            self.expected_slots[slot] = expected[index].clone()

        actual_output = output.detach().reshape(-1, layer.num_heads, layer.head_size).float().cpu()
        step_errors = []
        for request, (q_len, seq_len) in enumerate(zip(query_lengths, lengths)):
            if q_len != 1 or seq_len <= 1:
                continue
            table = current['block_table'][request]
            needed = (seq_len + block_size - 1) // block_size
            if len(table) < needed or any(block < 0 or block >= cache.shape[0] for block in table[:needed]):
                raise ValueError('history block table outside allocated cache')
            ids = [table[p // block_size] * block_size + p % block_size for p in range(seq_len)]
            if len(set(ids)) != len(ids):
                raise ValueError('history block table aliases distinct token positions')
            missing = sum(slot not in self.expected_slots for slot in ids)
            self.data['history_missing_slots'] += missing
            self.data['history_read_checks'] += 1
            if missing:
                self.data['history_read_failures'] += 1
                step_errors.append(None)
                continue  # Never read uninitialized historical slots.
            reference = torch.stack([self.expected_slots[slot] for slot in ids])
            actual_history = read_slots(ids)
            matched = (reference.view(torch.uint16) == actual_history.view(torch.uint16)).flatten(1).all(dim=1)
            bad_values = int((~matched).sum().item())
            self.data['history_value_checks'] += len(ids)
            self.data['history_value_failures'] += bad_values

            k, v = reference.float().split(layer.head_size, dim=-1)
            repeats = layer.num_heads // layer.num_kv_heads
            k = k.transpose(0, 1).repeat_interleave(repeats, dim=0).unsqueeze(0)
            v = v.transpose(0, 1).repeat_interleave(repeats, dim=0).unsqueeze(0)
            position = starts[request]
            query = current['query'][position].float()[None, :, None, :]
            fp32_output = functional.scaled_dot_product_attention(
                query, k, v, dropout_p=0.0, is_causal=False, scale=layer.impl.scale)[0, :, 0, :]
            expected_output = history_attention(current['query'][position], reference,
                scale=layer.impl.scale, **current['reference_plan']).float()
            actual = actual_output[position]
            finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected_output).all())
            error = float((actual-expected_output).abs().max().item()) if finite else None
            ok = finite and bool(torch.allclose(actual, expected_output,
                atol=self.data['attention_atol'], rtol=self.data['attention_rtol']))
            self.data['nonfinite_attention_checks'] += int(not finite)
            self.data['history_read_failures'] += int(not ok or bad_values > 0)
            fp32_error = float((actual-fp32_output).abs().max().item()) if finite else None
            fp32_ok = finite and bool(torch.allclose(actual,fp32_output,
                atol=self.data['attention_atol'],rtol=self.data['attention_rtol']))
            self.data['fp32_sdpa_diagnostic_failures'] += int(not fp32_ok)
            if fp32_error is not None:
                self.data['max_fp32_sdpa_abs_error'] = max(self.data['max_fp32_sdpa_abs_error'],fp32_error)
            label = 'first' if not self.reference_samples else ('first_fp32_difference' if not fp32_ok else None)
            if label and label not in self.reference_samples:
                self.reference_samples[label] = dict(query=current['query'][position].clone(),
                    history=reference.clone(),actual=actual.clone(),reference=expected_output.clone(),
                    fp32_sdpa=fp32_output.clone(),scale=layer.impl.scale,**current['reference_plan'])
            if error is not None:
                self.data['max_attention_abs_error'] = max(self.data['max_attention_abs_error'], error)
            step_errors.append(error)
        self.written_slots.update(slots)
        self.data['steps'].append(dict(
            query_lens=query_lengths, seq_lens=lengths, written_slots=slots,
            active_block_ids=[row[:(n+block_size-1)//block_size] for row,n in zip(current['block_table'], lengths)],
            history_attention_abs_errors=step_errors,
        ))

    def remove(self) -> None:
        super().remove()
        self.expected_slots.clear()
        self.reference_samples.clear()


def export_pp4_kv_references(worker: Any, directory: str) -> dict:
    import numpy as np
    import torch
    from vllm.distributed import get_pp_group
    rank=get_pp_group().rank_in_group
    path=Path(directory)/f'kv-reference-rank{rank}.npz'
    rows={}
    for layer,observer in worker._fluxmoe_pp4_kv_observers:
        for label,sample in observer.reference_samples.items():
            prefix=f'L{layer}_{label}_'
            for name,value in sample.items():
                if isinstance(value,torch.Tensor):
                    rows[prefix+name]=value.view(torch.uint16).numpy() if value.dtype==torch.bfloat16 else value.numpy()
                else:
                    rows[prefix+name]=np.asarray(value)
    if not rows:raise ValueError('no original-input CPU attention reference samples')
    with path.open('xb') as f:np.savez_compressed(f,**rows)
    return dict(pp_rank=rank,filename=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),arrays=len(rows))


def install_pp4_kv_observers(worker: Any) -> dict:
    from vllm.distributed import get_pp_group
    from vllm.model_executor.layers.attention import Attention
    rank = get_pp_group().rank_in_group
    if getattr(worker, '_fluxmoe_pp4_kv_observers', None) is not None:
        raise RuntimeError('all-layer KV observers already installed')
    layers = []
    for module in worker.model_runner.get_model().modules():
        if isinstance(module, Attention):
            match = re.search(r'(?:^|\.)layers\.(\d+)\.', module.layer_name)
            if match is None:
                raise ValueError('attention layer has no global Mixtral layer index')
            layers.append((int(match.group(1)), module))
    if [index for index,_ in layers] != list(range(rank*8,(rank+1)*8)):
        raise ValueError('exactly eight ordered rank-local attention layers required')
    installed = []
    try:
        for index, module in layers:
            installed.append((index, KVHistoryObserver(module)))
    except BaseException:
        for _, observer in installed:
            observer.remove()
        raise
    worker._fluxmoe_pp4_kv_observers = installed
    return pp4_kv_status(worker)


def pp4_kv_status(worker: Any) -> dict:
    from vllm.distributed import get_pp_group
    installed = getattr(worker, '_fluxmoe_pp4_kv_observers', None)
    if installed is None:
        raise RuntimeError('all-layer KV observers not installed')
    return dict(pp_rank=get_pp_group().rank_in_group, layers=[
        dict(global_layer=index, **copy.deepcopy(observer.data)) for index, observer in installed])


def remove_pp4_kv_observers(worker: Any) -> dict:
    result = pp4_kv_status(worker)
    for _, observer in worker._fluxmoe_pp4_kv_observers:
        observer.remove()
    del worker._fluxmoe_pp4_kv_observers
    return result


def audit_pp4_kv(rows: list[dict], before: list[dict], after: list[dict]) -> dict:
    """Pure-data evidence checks; allocation alone is never numerical evidence."""
    errors = []
    layers = []
    ranks = [row.get('pp_rank') for row in rows]
    if len(rows) != 4 or sorted(ranks, key=repr) != [0,1,2,3] or any(type(x) is not int for x in ranks):
        errors.append('KV observers must cover all four unique PP ranks')
    if len(before) != 4 or len(after) != 4:
        errors.append('missing initial/final worker allocations')
    def workers_by_rank(workers):
        return {worker.get('loading', {}).get('topology', {}).get('pp_rank'): worker for worker in workers}
    initial, final = workers_by_rank(before), workers_by_rank(after)
    if set(initial) != {0,1,2,3} or set(final) != {0,1,2,3}:
        errors.append('worker allocations have incomplete PP rank identity')
    totals = dict(cache_write_checks=0, history_read_checks=0, history_value_checks=0)
    for row in rows:
        rank = row.get('pp_rank')
        if type(rank) is not int or rank not in range(4):
            continue
        observed = row.get('layers', [])
        if [item.get('global_layer') for item in observed] != list(range(rank*8,(rank+1)*8)):
            errors.append(f'rank {rank}: missing/duplicate/out-of-order attention layers')
        for item in observed:
            label = 'layer ' + str(item.get('global_layer'))
            layers.append(item.get('global_layer'))
            if item.get('history_oracle') != 'retained original BF16 K/V inputs, not the cache being tested':
                errors.append(label + ': independent original-input history oracle missing')
            if item.get('attention_reference') != REFERENCE:
                errors.append(label + ': inspected BF16 tiled arithmetic reference missing')
            for key in ('prefill_forwards','decode_forwards','chunked_prefill_forwards','rewritten_slots',
                        'cache_write_checks','history_read_checks','history_value_checks'):
                value = item.get(key)
                if type(value) is not int or value <= 0:
                    errors.append(label + ': positive observed ' + key + ' required')
                if key in totals and type(value) is int:
                    totals[key] += value
            for key in ('cache_write_failures','history_read_failures','history_missing_slots',
                        'history_value_failures','nonfinite_attention_checks'):
                if type(item.get(key)) is not int or item[key] != 0:
                    errors.append(label + ': zero observed ' + key + ' required')
            maximum = item.get('max_attention_abs_error')
            if type(maximum) not in (int,float) or not math.isfinite(maximum) or maximum < 0:
                errors.append(label + ': finite attention error required')
            if not item.get('steps'):
                errors.append(label + ': raw attention steps missing')
        first = initial.get(rank, {}).get('kv_cache', {})
        last = final.get(rank, {}).get('kv_cache', {})
        if not first.get('tensors') or first.get('tensors') != last.get('tensors'):
            errors.append(f'rank {rank}: KV storage changed/missing within run')
        for key in ('tensor_bytes','num_blocks'):
            if type(first.get(key)) is not int or first[key] <= 0 or first.get(key) != last.get(key):
                errors.append(f'rank {rank}: KV {key} missing/unstable')
    if sorted(layers, key=repr) != sorted(range(32), key=repr):
        errors.append('KV numeric observations must cover exactly all 32 global layers')
    return dict(status='failed' if errors else 'passed', errors=errors, global_layers=len(layers),
                counts=totals, formal_performance_allowed=False,
                note='Diagnostic numerical KV evidence only; GPU execution and memory/lifecycle validation still required')
