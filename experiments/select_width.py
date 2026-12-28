"""Select SCA widths using reference-set balanced accuracy only."""
import json
import math
import os
import sys
import time

from common.paths import artifact

here=artifact('lre_six_20261223/reference_selection')


def select_width(curve):
    """Keep the archived 5–100 curve, selecting the first maximum over 20–100."""
    if len(curve) != 96 or not all(map(math.isfinite, curve)):
        raise ValueError("Expected finite reference scores for widths 5 through 100")
    return max(range(20, 101), key=lambda k: curve[k-5])


def save(file,d):
 tmp=file.with_suffix('.tmp')
 tmp.write_text(json.dumps(d,ensure_ascii=False))
 tmp.replace(file)
def run(m):
 import numpy as np
 import torch
 from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
 from common.models import SUBJECTS
 here.mkdir(parents=True, exist_ok=True)
 t0=time.monotonic()
 def log(*a): print(m,round(time.monotonic()-t0,2),*a,flush=True)
 meta=json.loads((here.parent/'inputs'/(m+'.json')).read_text())
 l=meta['layer']
 from collections import Counter,defaultdict
 def clean(x):return x.split('\n')[0].strip().rstrip('.').split('. ')[0].split('  ')[0].strip()
 raw=json.loads(next(here.parents[1].glob('all_answers_'+m+'*/all.json')).read_text())['answers']
 states=np.load(here.parent/'probe'/(m+'.npz'),allow_pickle=False)
 nt=states['names'].tolist()
 refs=[r['name'] for r in json.loads((here.parents[1]/meta['reference_file']).read_text())['people']]
 assert nt[:3000]==refs and len(set(refs))==3000 and states['layer']==l
 key=str.lower if m.startswith('glm') else str
 data={}
 for a,d in meta['attrs'].items():
  assert set(d['test']).isdisjoint(refs)
  v=list(d['values']);canon={key(y):y for y in v}
  count=defaultdict(Counter)
  for n in refs:
   y=clean(raw[n][a][0])
   if y:count[key(y)][y]+=1
  for token in sorted(set(count)-set(canon)):
   y=count[token].most_common(1)[0][0];canon[token]=y;v.append(y)
  data[a]=dict(values=v,labels=[canon.get(key(clean(raw[n][a][0]))) for n in refs])
 vs=list(dict.fromkeys(v for z in data.values() for v in z['values']))
 log('words',len(vs))
 path=SUBJECTS[m];tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 cfg=AutoConfig.from_pretrained(path,local_files_only=True)
 cfg.num_hidden_layers=l+1
 if getattr(cfg,'layer_types',None):cfg.layer_types=cfg.layer_types[:l+1]
 model=AutoModelForCausalLM.from_pretrained(path,config=cfg,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').model.eval()
 prefix=(tok.bos_token or '\n')+' '
 ids=[tok(prefix+s,add_special_tokens=False)['input_ids'] for s in vs]
 order=sorted(range(len(vs)),key=lambda i:len(ids[i]))
 x=torch.empty((len(vs),cfg.hidden_size),dtype=torch.float32)
 for i in range(0,len(vs),128):
  ix=order[i:i+128]
  n=max(len(ids[j]) for j in ix)
  b=torch.tensor([ids[j]+[0]*(n-len(ids[j])) for j in ix])
  h=model(b,output_hidden_states=True,use_cache=False).hidden_states[l]
  x[ix]=h[range(len(ix)),[len(ids[j])-1 for j in ix]]
  log('encoded',i+len(ix),n)
 assert torch.isfinite(x).all()
 np.savez(here/f'words_{m}.npz',x=x.numpy(),values=vs,layer=l)

 out={}
 for a,z in data.items():
  t=torch.load((here.parents[1]/meta['reference_file']).parent/f'{a}.pt',weights_only=True,map_location='cpu')
  V=t['dirs'][l][:,:100].double()
  mu=torch.from_numpy(states['x'][[nt.index(n) for n in t['names']]]).double().mean(0)@V
  mu[:50]=t['place'][l][:,:50].double().mean(0)
  X=torch.from_numpy(states['x'][:3000]).double()@V-mu
  valid=[i for i,y in enumerate(z['labels']) if y]
  v=sorted(set(z['labels'][i] for i in valid))
  C=torch.from_numpy(x[[vs.index(y) for y in v]].numpy()).double()@V
  C-=torch.from_numpy(x[[vs.index(y) for y in t['values']]].numpy()).double().mean(0)@V
  ids=np.array([v.index(z['labels'][i]) for i in valid])
  freq=np.bincount(ids);assert freq.min()>0
  X=X[valid];S=X[:,:4]@C[:,:4].T;curve=[]
  for j in range(4,100):
   S.addr_(X[:,j],C[:,j])
   win=S.argmax(1).numpy()
   curve.append(float(100*np.mean(np.bincount(ids[win==ids],minlength=len(v))/freq)))
  best=select_width(curve)
  out[a]=dict(k=best,valid=len(ids),classes=len(v),curve=curve)
  log(a,len(ids),len(v),best,curve[best-5])
 save(here/f'k_{m}.json',out)
if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if not sys.argv[1:]:
        raise SystemExit('Expected at least one model name')
    import torch
    with torch.inference_mode():
        for model in sys.argv[1:]:
            run(model)
