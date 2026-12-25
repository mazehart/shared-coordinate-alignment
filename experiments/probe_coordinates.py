from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import torch,numpy as np,json
from pathlib import Path
p=artifact('lre_six_20261223/probe')
for m in ['llama-8b','qwen3-8b','glm4-9b']:
 meta=json.loads((p.parent/'inputs'/(m+'.json')).read_text())
 l=meta['layer'];s=np.load(m+'.npz');n=s['names'].tolist();x=s['x'].astype('float64')
 assert l==s['layer']
 for a,d in meta['attrs'].items():
  t=torch.load((p.parents[1]/meta['reference_file']).parent/(a+'.pt'),weights_only=True,map_location='cpu')
  assert t['values']==d['values'] and l in t['layers']
  V=t['dirs'][l][:,:50].double().numpy()
  z=x@V;place=t['place'][l].double().numpy()
  matched=[n.index(nm) for nm in t['names']]
  assert max(matched)<3000 and len(matched)==len(set(matched))
  err=np.linalg.norm(place-z[matched])/np.linalg.norm(place)
  print(m,a,len(matched),err,flush=True)
  np.savez('diagnostic_'+m+'_'+a+'.npz',z=z,mean=place.mean(0),err=err,layer=l,names=s['names'],nmatched=len(matched))
