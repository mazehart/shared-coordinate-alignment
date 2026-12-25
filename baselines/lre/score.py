"""Offline top-1 within the candidate list, using projected first-token logits."""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import sys,os,json,csv,statistics as st
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''

import torch,lm
from transformers import AutoTokenizer
from safetensors import safe_open
out=Path('full_read_v1')
m=sys.argv[1]
meta=json.loads((out/(m+'.json')).read_text())
path=Path(lm.path_of(m))
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
idx=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
def get(k):
 with safe_open(str(path/idx[k]),framework='pt',device='cpu') as f:return f.get_tensor(k).float()
norm=get('model.norm.weight')
head=get('lm_head.weight' if 'lm_head.weight' in idx else 'model.embed_tokens.weight')
eps=json.loads((path/'config.json').read_text())['rms_norm_eps']
rows=[]
for file in sorted(out.glob(f'lre_{m}_*_*.pt')):
 a,trial=file.stem.rsplit('_',2)[1:]
 d=meta[a]
 data=torch.load(file,map_location='cpu',weights_only=True)
 assert data['names']==d['names']
 v=d['values'];labels=d['labels']
 ids=[tok.encode(' '+x,add_special_tokens=False)[0] for x in v]
 vec=head[ids]
 records=dict(values=v,ids=ids,winners={})
 for beta in sorted(set([1.]+torch.linspace(0,10 if m=='llama-8b' else 5,21).tolist())):
  z=data['wh']*beta+data['b']
  scores=(z*torch.rsqrt(z.square().mean(-1,keepdim=True)+eps)*norm)@vec.T
  assert scores.isfinite().all()
  wins=[t.nonzero().view(-1).tolist() for t in scores.eq(scores.amax(1,keepdim=True))]
  records['winners'][str(beta)]=wins
  sub=[]
  for seed in range(3):
   groups={}
   for i in range(seed*100,(seed+1)*100):
    lab=labels[i]
    if not lab:continue
    match=v.index(lab) in wins[i];ties=len(wins[i])
    groups.setdefault(lab,[]).append([match/ties,int(match and ties==1),int(match)])
   stats=[sum(map(len,groups.values())),len(groups),len(v),len(set(ids))]
   stats.extend([100*st.mean(st.mean(x[j] for x in g) for g in groups.values()) for j in range(3)])
   sub.append(stats)
   rows.append([m,a,trial,beta,seed]+stats)
  row=[m,a,trial,beta,'mean']+[st.mean(vals) for vals in zip(*sub)]
  rows.append(row)
  if beta==1:print(row)
 (file.with_suffix('.json')).write_text(json.dumps(records))
assert rows
with open(out/('lre_ba_'+m+'.csv'),'w') as f:
 w=csv.writer(f);w.writerow('model attribute trial beta seed n classes vocab unique_tokens ba lower upper'.split());w.writerows(rows)
