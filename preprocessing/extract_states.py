"""Extract the complete name state at the fixed evaluation layer on CPU."""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from pathlib import Path
import os,sys,json,time,torch,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoConfig
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
here=artifact('lre_six_20261223/probe')

from common.models import SUBJECTS
m=sys.argv[1]
meta=json.loads((here.parent/'inputs'/(m+'.json')).read_text())
l=meta['layer']
people=json.loads((here.parents[1]/meta['reference_file']).read_text())['people']
ref=[x['name'] for x in people]
test=meta['attrs']['country']['test']
assert len(set(ref))==3000 and len(set(test))==294 and set(ref).isdisjoint(test)
names=ref+list(dict.fromkeys(test))
path=SUBJECTS[m];tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
cfg=AutoConfig.from_pretrained(path,local_files_only=True)
cfg.num_hidden_layers=l+1
if getattr(cfg,'layer_types',None):cfg.layer_types=cfg.layer_types[:l+1]
model=AutoModelForCausalLM.from_pretrained(path,config=cfg,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').model.eval()
prefix=(tok.bos_token or '\n')+' '
ids=[tok(prefix+s,add_special_tokens=False)['input_ids'] for s in names]
order=sorted(range(len(names)),key=lambda i:len(ids[i]))
x=np.empty((len(names),cfg.hidden_size),dtype=np.float32)
t0=time.monotonic()
with torch.inference_mode():
 for i in range(0,len(names),256):
  ix=order[i:i+256]
  n=max(len(ids[j]) for j in ix)
  b=torch.tensor([ids[j]+[0]*(n-len(ids[j])) for j in ix])
  states=model(b,output_hidden_states=True,use_cache=False).hidden_states[l]
  x[ix]=states[range(len(ix)),[len(ids[j])-1 for j in ix]].numpy()
  print(m,i+len(ix),round(time.monotonic()-t0,1),flush=True)
assert np.isfinite(x).all()
np.savez(here/(m+'.tmp.npz'),names=names,x=x,layer=l)
(here/(m+'.tmp.npz')).replace(here/(m+'.npz'))
