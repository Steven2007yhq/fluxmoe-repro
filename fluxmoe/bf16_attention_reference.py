"""CPU reference for the inspected vLLM 0.29 Triton BF16 decode arithmetic.

FP32 SDPA is also retained as a diagnostic, but omits this kernel's BF16
rounding of *unnormalized* probabilities before P@V. Reproduce that rounding,
the online tile normalization and 3D segment reduction, without GPU kernels
or reading the KV cache under test. This is correctness instrumentation only.
"""
from __future__ import annotations

REFERENCE = 'CPU tiled online softmax; unnormalized P rounded BF16 before PV; FP32 segment reduction; BF16 output'


def launch_plan(metadata, *, batch_invariant=False, use_td=False):
    if use_td:
        raise ValueError('tensor-descriptor path not inspected on A40')
    use_3d = (
        metadata.seq_threshold_3D is not None
        and metadata.num_par_softmax_segments is not None
        and metadata.softmax_segm_output is not None
        and metadata.softmax_segm_max is not None
        and metadata.softmax_segm_expsum is not None
        and metadata.max_query_len == 1
        and len(metadata.seq_lens) <= metadata.seq_threshold_3D
        and not batch_invariant)
    return dict(tile_size=16 if use_3d else 32,
                num_segments=int(metadata.num_par_softmax_segments) if use_3d else 1)


def history_attention(query, history, *, scale, tile_size, num_segments):
    """query [H,D], original history [N,Hkv,2D], CPU BF16 -> [H,D]."""
    import math
    import torch
    if (query.device.type != 'cpu' or history.device.type != 'cpu'
            or query.dtype != torch.bfloat16 or history.dtype != torch.bfloat16
            or query.ndim != 2 or history.ndim != 3 or history.shape[-1] != 2*query.shape[-1]
            or query.shape[0] % history.shape[1] or not 0 < history.shape[0] <= 512
            or tile_size not in (16, 32) or type(num_segments) is not int or not 1 <= num_segments <= 128
            or not math.isfinite(scale) or scale <= 0
            or not torch.isfinite(query).all() or not torch.isfinite(history).all()):
        raise ValueError('unsupported/nonfinite BF16 history reference inputs')
    length, heads, size = history.shape[0], query.shape[0], query.shape[-1]
    k, v = history.float().split(size, dim=-1)
    repeats = heads // history.shape[1]
    k = k.transpose(0, 1).repeat_interleave(repeats, dim=0)
    v = v.transpose(0, 1).repeat_interleave(repeats, dim=0)
    q = query.float().unsqueeze(1)
    tiles_per_segment = (length + num_segments*tile_size-1)//(num_segments*tile_size)
    segment_span = tiles_per_segment*tile_size
    maxima, denominators, numerators = [], [], []
    for begin in range(0, length, segment_span):
        maximum = torch.full((heads,), -float('inf'))
        denominator = torch.ones(heads)
        numerator = torch.zeros(heads, size)
        for start in range(begin, min(length, begin+segment_span), tile_size):
            stop = min(length, start+tile_size)
            scores = torch.bmm(q, k[:,start:stop].transpose(1, 2))[:,0,:]*scale
            next_maximum = torch.maximum(maximum, scores.max(dim=-1).values)
            probability = torch.exp(scores-next_maximum[:,None])
            alpha = torch.exp(maximum-next_maximum)
            denominator = denominator*alpha+probability.sum(dim=-1)
            # vLLM triton_unified_attention.py: tl.dot(P.to(V.dtype), V)
            numerator = numerator*alpha[:,None] + torch.bmm(
                probability.to(torch.bfloat16).float().unsqueeze(1),v[:,start:stop])[:,0,:]
            maximum = next_maximum
        maxima.append(maximum);denominators.append(denominator);numerators.append(numerator)
    maxima = torch.stack(maxima)
    alpha = torch.exp(maxima-maxima.max(dim=0).values)
    denominator = (torch.stack(denominators)*alpha).sum(dim=0)
    numerator = (torch.stack(numerators)*alpha[:,:,None]).sum(dim=0)
    return (numerator/denominator[:,None]).to(torch.bfloat16)
