"""Eq7 input contract. Accept observed byte/time samples, never nominal rates."""
import math
from .hybrid_contract import *
from .planner import initial_bandwidth_placement

def measured_rates(profile):
 require(profile['protocol']=='paper-beta-v1'and profile['status']=='completed'and profile['revision']==REVISION and profile['source_id']==source_id(),'actual current-source bandwidth profile required')
 require(profile['GPU_execution_verified']is True and profile['raw_reconstruction_bitwise_correct']is True,'GPU path/readback verification required')
 require(profile['byte_definition']=='uncompressed_BF16_output_bytes'and profile['no_profiler']is True,'same byte units/no-profiler required')
 rates={}
 for rank in range(4):
  r=profile['ranks'][str(rank)];rate={}
  for kind in('pinned_H2D_to_VMM','K1_packed_to_VMM'):
   samples=r[kind];require(len(samples)>=5,'at least5 observed independent windows per backend/rank')
   require(all(type(s['raw_bytes'])is int and s['raw_bytes']>0 and isinstance(s['GPU_ms'],(int,float))and math.isfinite(s['GPU_ms'])and s['GPU_ms']>0 and s['completed']is True for s in samples),'complete positive GPU byte/time observations required')
   rate[kind]=sum(s['raw_bytes']for s in samples)/(sum(s['GPU_ms']for s in samples)/1000)
  rates[rank]=(rate['pinned_H2D_to_VMM'],rate['K1_packed_to_VMM'])
 return rates
