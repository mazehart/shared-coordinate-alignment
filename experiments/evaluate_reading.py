from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from pathlib import Path
import json,statistics as st,torch
def score(mt,m,a,t,names,wh,bias,out,log):
 d=json.loads(Path('full_read_v1',m+'.json').read_text())[a]
 assert names==d['names']
 y=d['labels'];v=d['values']
 ids=[mt.tokenizer.encode(' '+x,add_special_tokens=False)[0] for x in v]
 def hit(p,y):return bool(p.strip()) and y.strip().lower().startswith(p.strip().lower())
 eligible=[i for i,p in enumerate(out['original']) if hit(p,out['labels'][i])]
 out.pop('write',None)
 out['held']=[]
 for s in range(3):
  ix=range(100*s,100*s+100);ban=set(names[ix.start:ix.stop])
  train=[i for i in eligible if names[i] not in ban]
  if not train:raise ValueError('empty calibration')
  beta=max(out['read'],key=lambda k:sum(hit(out['read'][k][i],out['labels'][i]) for i in train))
  c=sorted({v.index(y[i]) for i in ix if y[i]})
  S=mt.lm_head(wh[ix.start:ix.stop]*beta+bias)[:,[ids[j] for j in c]]
  wins=S.eq(S.amax(1,keepdim=True)).cpu()
  groups={v[j]:[] for j in c}
  for row,i in enumerate(ix):
   if y[i]:groups[y[i]].append(float(wins[row,c.index(v.index(y[i]))])/int(wins[row].sum()))
  out['held'].append(dict(seed=s,beta=beta,n=len(train),BA=100*st.mean(map(st.mean,groups.values()))))
 log('held',a,out['held'])
