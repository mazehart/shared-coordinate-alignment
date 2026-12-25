"""LRE reading over the full candidate vocabulary: python run.py read-full llama-8b"""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import os,sys,json,random,hashlib
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''

from baselines.lre import adapter as o
from common import lm
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoConfig
from copy import deepcopy
out=Path('full_read_v1')
m=sys.argv[1]
meta=json.loads(Path('inputs',m+'.json').read_text())
refs=json.loads((Path('..')/meta['reference_file']).read_text())['people']
n=meta['layer']
path=lm.path_of(m)
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
cfg=AutoConfig.from_pretrained(path,local_files_only=True)
cfg.num_hidden_layers=n
model=AutoModelForCausalLM.from_pretrained(path,config=cfg,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').eval().requires_grad_(False)
mt=o.MT(model,tok)
@torch.inference_mode()
def run(folder,dest):
 a=folder.parent.name;trial=int(folder.name)
 d=meta['attrs'][a];sample=o.data.RelationSample
 random.seed(123456+trial)
 rel=o.data.Relation(a,['{}'+d['suffix']],[],[sample(r['name'],r['answers'][a]) for r in refs if r['answers'][a] in d['values']],o.data.RelationProperties('factual','person',a,False,'MANY_TO_ONE',True))
 train,_=rel.split(8)
 def cached(**kw):
  key=hashlib.sha256(kw['prompt'].encode()).hexdigest()
  return o.F.Order1ApproxOutput(**torch.load(folder/(key+'.pt'),map_location='cpu',weights_only=True))
 o.F.order_1_approx=cached
 op=o.operators.JacobianIclMeanEstimator(mt=mt,h_layer=n-1)(train)
 file=folder/'result.json'
 check=json.loads(file.read_text()) if file.exists() else None
 if check:assert check['template']==op.prompt_template
 names=d['test'];ids=[]
 for name in names:
  i,x=o.F.find_subject_token_index(mt=mt,prompt=op.prompt_template.format(name),subject=name)
  ids.append(x.input_ids[0,:i+1])
 common=0
 while common<min(map(len,ids))-1 and all(t[common]==ids[0][common] for t in ids):common+=1
 print(a,trial,'prefix',common,flush=True)
 H=torch.empty(len(ids),cfg.hidden_size)
 def grab(module,inp,res):
  nonlocal h
  h=o.F.untuple(res)
 h=None
 hook=model.model.layers[-1].register_forward_hook(grab)
 cache=model.model(input_ids=ids[0][None,:common],use_cache=True).past_key_values
 for size in sorted(set(map(len,ids))):
  ix=[j for j,t in enumerate(ids) if len(t)==size]
  for b in range(0,len(ix),32):
   rows=ix[b:b+32]
   past=deepcopy(cache)
   past.batch_repeat_interleave(len(rows))
   model.model(input_ids=torch.stack([ids[j][common:] for j in rows]),past_key_values=past,use_cache=True)
   H[rows]=h[:,-1]
 hook.remove()
 WH=H@op.weight.T
 print('states',a,WH.shape,flush=True)
 if check:
  bet=1.
  logits=mt.lm_head(WH*bet+op.bias)
  found=[tok.decode(i) for i in logits.argmax(-1).tolist()]
  hits=sum(x==y for x,y in zip(found,check['read'][str(bet)]))
  print('reference first token matches',hits,'/300',flush=True)
  assert hits>=299
 tmp=dest.with_suffix('.tmp')
 torch.save(dict(wh=WH,b=op.bias,template=op.prompt_template,names=names),tmp);tmp.replace(dest)
for folder in sorted(Path('official_results',m).glob('*/*'),key=lambda f:(int(f.name),f.parent.name!='occupation')):
 dest=out/f'lre_{m}_{folder.parent.name}_{folder.name}.pt'
 if not dest.exists() and len(list(folder.glob('*.pt')))==8:run(folder,dest)
