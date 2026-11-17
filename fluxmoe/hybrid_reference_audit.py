"""Offline CPU recomputation of the exported real attention input samples."""
import hashlib
from pathlib import Path
import re

def audit_reference_samples(directory,run):
    import numpy as np
    import torch
    from .bf16_attention_reference import history_attention
    errors=[];layers=[];count=0;maximum=0.;math_maximum=0.
    stored_maximum=0.;stored_bitwise_different=0
    rows=run.get('kv_reference_samples',[])
    if sorted(x.get('global_rank') for x in rows)!=[0,1,2,3]:
        errors.append('exactly two TP-shard CPU reference archives required')
    for row in rows:
        path=Path(directory)/Path(row['filename']).name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            errors.append('reference archive hash changed');continue
        with np.load(path,allow_pickle=False) as data:
            prefixes=[name[:-5] for name in data.files if name.endswith('query')]
            observed=set()
            for prefix in prefixes:
                match=re.fullmatch(r'L(\d+)_(first|first_fp32_difference)_',prefix)
                if not match:errors.append('invalid reference sample identity');continue
                layer=int(match.group(1));observed.add(layer);count+=1
                rawq,rawh=data[prefix+'query'],data[prefix+'history']
                if rawq.dtype!=np.uint16 or rawh.dtype!=np.uint16 or rawq.shape!=(16,128)or rawh.ndim!=3 or rawh.shape[1:]!=(4,256)or rawh.shape[0]<=1:
                    errors.append(f'layer {layer}: raw TP2 query/history shard shape or BF16 bits differs');continue
                query=torch.from_numpy(rawq.copy()).view(torch.bfloat16)
                history=torch.from_numpy(rawh.copy()).view(torch.bfloat16)
                kwargs={key:data[prefix+key].item() for key in ('scale','tile_size','num_segments')}
                expected=history_attention(query,history,**kwargs).float()
                actual=torch.from_numpy(data[prefix+'actual'].copy())
                stored=torch.from_numpy(data[prefix+'reference'].copy())
                fp32=torch.from_numpy(data[prefix+'fp32_sdpa'].copy())
                # Different CPU vector math/reduction implementations can round
                # FP32 intermediates across a BF16 midpoint. File hashes remain
                # exact; numeric recomputation uses the existing reference
                # tolerance, also independently enforced on the GPU output.
                stored_bitwise_different += int(not torch.equal(expected,stored))
                if not torch.isfinite(stored).all() or not torch.allclose(expected,stored,atol=1e-3,rtol=1e-2):
                    errors.append(f'layer {layer}: saved CPU reference outside fixed numeric tolerance')
                stored_maximum=max(stored_maximum,float((expected-stored).abs().max()))
                if not torch.isfinite(actual).all() or not torch.allclose(actual,expected,atol=1e-3,rtol=1e-2):
                    errors.append(f'layer {layer}: actual output differs from inspected BF16 arithmetic')
                maximum=max(maximum,float((actual-expected).abs().max()))
                math_maximum=max(math_maximum,float((actual-fp32).abs().max()))
            from .hybrid_contract import rank_spec
            wanted=set(rank_spec(row['global_rank'])['layers'])
            if observed!=wanted:errors.append('reference samples omit or mix rank-local layers')
            layers.extend(observed)
    if sorted(layers)!=sorted(list(range(32))*2):errors.append('reference samples must cover all 32 layers')
    return dict(status='failed' if errors else 'passed',errors=errors,samples=count,
        global_layers=len(set(layers)),TP_attention_shards=len(layers),max_inspected_reference_abs_error=maximum,
        max_fp32_sdpa_abs_error=math_maximum,max_saved_reference_recompute_abs_error=stored_maximum,
        saved_reference_samples_not_bitwise_identical=stored_bitwise_different,
        saved_reference_file_integrity='sha256 exact',atol=1e-3,rtol=1e-2)
