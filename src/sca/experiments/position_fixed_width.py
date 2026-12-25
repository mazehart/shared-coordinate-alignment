"""Run from lre_six_20261223 directory, with templates file as second argument. CPU, first 100 of seed zero."""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import os,sys,json,csv,statistics as st,runpy
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='16',MKL_NUM_THREADS='16',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
import torch,numpy as np
torch.set_num_threads(16); torch.set_num_interop_threads(1)
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoConfig

from sca.models import SUBJECTS
m=sys.argv[1]
W=runpy.run_path(sys.argv[2])['WORDINGS']
D=Path('full_read_v1')
load=lambda p:json.loads(p.read_text())
meta=load(Path('inputs')/(m+'.json'))
data=load(D/(m+'.json'));old=load(D/('ours_'+m+'.json'))
l=meta['layer']
states=np.load('probe/'+m+'.npz'); nt=states['names'].tolist()
words=np.load(D/('words_'+m+'.npz')); vs=words['values'].tolist()
assert states['layer']==words['layer']==l
path=SUBJECTS[m]
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
cfg=AutoConfig.from_pretrained(path,local_files_only=True)
cfg.num_hidden_layers=l
if getattr(cfg,'layer_types',None):cfg.layer_types=cfg.layer_types[:l]
model=AutoModelForCausalLM.from_pretrained(path,config=cfg,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').model.eval()
model.norm=torch.nn.Identity()
prefix=(tok.bos_token or '\n')+' '
enc=lambda s: tok(s,add_special_tokens=False)['input_ids']
def extract(names,t):
 before,after=t.split('{n}')
 ids=[enc(prefix+before+n) for n in names]
 assert all(enc(prefix+before+n+after)[:len(u)]==u for u,n in zip(ids,names))
 width=max(map(len,ids))
 with torch.inference_mode():
  b=torch.tensor([u+[0]*(width-len(u)) for u in ids])
  return model(b,use_cache=False).last_hidden_state[range(len(ids)),[len(u)-1 for u in ids]].double()
names=data['country']['names'][:100]
first=extract(names,W['country']['first'])
cache=torch.from_numpy(states['x'][[nt.index(n) for n in names]]).double()
print('state difference',m,(first-cache).abs().max().item(),flush=True,file=sys.stderr)
w=csv.writer(sys.stdout)
w.writerow(['model','layer','attribute','seed','N','V','first','end','cached','first_pred_match','state_max_abs'])
for a,z in data.items():
 assert names==z['names'][:100]==meta['attrs'][a]['test'][:100]
 v=z['values']; y=z['labels'][:100]
 vocab=sorted({v.index(t) for t in y if t})
 t=torch.load((Path('..')/meta['reference_file']).parent/f'{a}.pt',weights_only=True,map_location='cpu')
 n=len(t['values']);assert v[:n]==t['values']
 V=t['dirs'][l][:,:20].double()
 C=torch.from_numpy(words['x'][[vs.index(j) for j in v]]).double()@V
 C-=C[:n].mean(0)
 def pred(H):
  S=(H@V-t['place'][l][:,:20].double().mean(0))@C.T
  if H is cache:assert S.argmax(1).tolist()==old[a]['20'][:100]
  return [v[vocab[j]] for j in S[:,vocab].argmax(1).tolist()]
 def score(p):return 100*st.mean(st.mean(p[i]==v[j] for i,b in enumerate(y) if b==v[j]) for j in vocab)
 pc=pred(cache);pf=pred(first);pe=pred(extract(names,W[a]['end']))
 w.writerow([m,l,a,0,sum(bool(q) for q in y),len(vocab),score(pf),score(pe),score(pc),sum(i==j for i,j in zip(pc,pf)),(first-cache).abs().max().item()])
 sys.stdout.flush()
