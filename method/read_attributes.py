"""Recompute candidate matching for each extended vocabulary, without refitting any parameters."""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from pathlib import Path
import os,sys,json,time,torch,numpy as np,hashlib
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoConfig
assert os.environ['CUDA_VISIBLE_DEVICES']==''
here=artifact('lre_six_20261223/full_read_v1')

from common.models import SUBJECTS
def save(file,d):
 tmp=file.with_suffix('.tmp')
 tmp.write_text(json.dumps(d,ensure_ascii=False))
 tmp.replace(file)
@torch.inference_mode()
def run(m):
 t0=time.monotonic()
 def log(*a): print(m,round(time.monotonic()-t0,2),*a,flush=True)
 meta=json.loads((here.parent/'inputs'/(m+'.json')).read_text())
 old=json.loads((here.parent/'read20'/(m+'.json')).read_text())
 l=meta['layer']
 src=here/(m+'.json')
 while not src.exists():
  if time.monotonic()-t0 > 300: raise FileNotFoundError(src)
  time.sleep(1)
 data=json.loads(src.read_text())
 states=np.load(here.parent/'probe'/(m+'.npz'),allow_pickle=False)
 assert states['layer']==l and set(data)==set(meta['attrs'])
 nt=states['names'].tolist()
 refs=[r['name'] for r in json.loads((here.parents[1]/meta['reference_file']).read_text())['people']]
 assert nt[:3000]==refs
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
 out={}; audit={}
 for a,z in data.items():
  names=z['names']; assert names==meta['attrs'][a]['test'] and len(names)==300 and len(set(names))==294 and not set(names)&set(refs)
  H=torch.from_numpy(states['x'][[nt.index(n) for n in names]]).double()
  t=torch.load((here.parents[1]/meta['reference_file']).parent/f'{a}.pt',weights_only=True,map_location='cpu')
  n=len(t['values']); assert z['values'][:n]==t['values']==old[a]['v']
  V=t['dirs'][l][:,:50].double()
  P=t['place'][l][:,:50].double()
  X=H@V-P.mean(0)
  C=x[[vs.index(v) for v in z['values']]].double()@V
  C-=C[:n].mean(0)
  out[a]={};audit[a]={}
  for k in (5,20,50):
   scores=X[:,:k]@C[:,:k].T
   assert torch.isfinite(scores).all()
   out[a][str(k)]=scores.argmax(1).tolist()
   audit[a][str(k)]=scores[:,:n].argmax(1).tolist()
  log(a,n,len(z['values']), 'old20 matches',sum(a1==a2 for a1,a2 in zip(audit[a]['20'],old[a]['pred'])))
 save(here/f'ours_audit_{m}.json',audit)
 save(here/f'ours_{m}.json',out)
 log('done',hashlib.sha256(src.read_bytes()).hexdigest())
for m in sys.argv[1:]:run(m)
