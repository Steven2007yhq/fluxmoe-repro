"""Indexed all99position layer comparison, streaming arrays rather than loading GBs."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from .activation_trace import TARGETS
from .hybrid_contract import *
ORDER={'layer_input':0,'input_norm':1,'attention_output':2,'post_attention_norm':3,'router_output':4,'moe_output':5,'layer_output':6}
REQUIRED=set(ORDER)-{'router_output'}

def index(directory):
 rows={};ranks=[];coverage={}
 for path in sorted(Path(directory).glob('rank*/manifest.json')):
  m=read(path);require(m['status']=='completed','incomplete layer capture');rank=m['global_rank'];ranks.append(rank)
  require(set(map(tuple,m['targets']))==set(TARGETS),'known99position coverage changed')
  for r in m['rows']:
   p=path.parent/r['filename'];require(sha(p)==r['sha256'],'activation payload changed')
   for i,label in enumerate(r['labels']):
    req,pos=label['request'],label['input_position'];key=(rank,m['round'],req,pos,r['global_layer'],r['stage'],r['tensor'])
    require(key not in rows,'duplicate semantic activation');rows[key]=(p,i,tuple(r['shape']))
    coverage.setdefault((rank,req,pos,r['global_layer']),set()).add(r['stage'])
  for req,pos in TARGETS:
   for layer in rank_spec(rank)['layers']:require(REQUIRED<=coverage.get((rank,req,pos,layer),set()),'missing required target/layer/stage activation')
 require(sorted(ranks)==[0,1,2,3],'both full32layer TP ranks required');return rows

def compare(left,right):
 x,y=index(left),index(right);require(set(x)==set(y),'activation semantic coverage differs')
 @lru_cache(maxsize=4)
 def array(path):return np.load(path,allow_pickle=False,mmap_mode='r')
 failures=[];first={}
 for key in sorted(x,key=lambda k:(k[0],k[1],k[2],k[3],k[4],ORDER[k[5]],k[6])):
  p,i,shape=x[key];q,j,other=y[key];require(shape==other,'same-position activation layout differs')
  a,b=array(p)[i],array(q)[j];require(np.isfinite(a).all()and np.isfinite(b).all(),'nonfinite activation')
  diff=np.abs(a.astype(np.float64)-b.astype(np.float64));bad=diff>ATOL+RTOL*np.abs(a.astype(np.float64))
  if bad.any():
   row=dict(global_rank=key[0],round=key[1],request=key[2],input_position=key[3],layer=key[4],stage=key[5],tensor=key[6],max_abs_error=float(diff.max()),bad_values=int(bad.sum()))
   failures.append(row);first.setdefault(key[:4],row)
 earliest={}
 for item in failures:
  key=(item['round'],item['request'],item['input_position'])
  if key not in earliest or (item['layer'],ORDER[item['stage']])<(earliest[key]['layer'],ORDER[earliest[key]['stage']]):earliest[key]=item
 return dict(first_global_divergences=list(earliest.values()),status='failed'if failures else'passed',rows=len(x),first_divergences=list(first.values()),failures=failures,atol=ATOL,rtol=RTOL,
   scope='all99knownfailedpositions x32layers x2TP ranks; first captured boundary, not unique causal root proof')

def main():
 import argparse,traceback
 p=argparse.ArgumentParser(description=__doc__)
 for name in('reference','paged','output'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args()
 try:result=compare(a.reference,a.paged)
 except BaseException as exc:result=dict(status='failed',error=repr(exc),traceback=traceback.format_exc(),formal_performance_allowed=False)
 save(a.output,result);require(result['status']=='passed','layer comparison failed; inspect preserved first_divergences/coverage error')
if __name__=='__main__':main()

