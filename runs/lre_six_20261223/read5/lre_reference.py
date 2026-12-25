"""CPU-only selection for completed descriptor trials. Run from lre_six_20261223."""
import os,sys,time,random,hashlib,json,statistics,csv,traceback,fcntl
from pathlib import Path
from collections import Counter,defaultdict
from copy import deepcopy
os.environ.update(CUDA_VISIBLE_DEVICES='',MKL_NUM_THREADS='12',OMP_NUM_THREADS='12',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
sys.path.insert(0,'.')
OUT=Path('read5/reference_selection')
lock=(OUT/'lre_reference.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
pid=int(Path('read5/only_read.pid').read_text())
def stamp():
 p=Path('/proc',str(pid),'stat')
 return p.read_text().split()[21] if p.exists() else None
started=stamp()
import official as o
from sca import lm
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoConfig
torch.set_num_threads(12);torch.set_num_interop_threads(1)
def load(p):return json.loads(p.read_text())
def clean(x):return x.split('\n')[0].strip().rstrip('.').split('. ')[0].split('  ')[0].strip()
def setup(m):
 global meta,refs,n,tok,cfg,model,mt,raw
 meta=load(Path('inputs',m+'.json'));n=meta['layer']
 refs=load(Path('..')/meta['reference_file'])['people']
 raw=load(next(Path('..').glob('all_answers_'+m+'_*/all.json')))['answers']
 path=lm.path_of(m)
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 cfg=AutoConfig.from_pretrained(path,local_files_only=True);cfg.num_hidden_layers=n
 if getattr(cfg,'layer_types',None):cfg.layer_types=cfg.layer_types[:n]
 model=AutoModelForCausalLM.from_pretrained(path,config=cfg,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').eval().requires_grad_(False)
 mt=o.MT(model,tok)
def groups(Y,width):
 for start in range(0,len(Y),width):
  subset=Y[start:start+width];values=list(dict.fromkeys(x for x in subset if x))
  if not values:continue
  ix=[i for i,x in enumerate(subset) if x]
  counts=Counter(subset)
  weights=torch.tensor([100./len(values)/counts[subset[i]] for i in ix],dtype=torch.float64)
  yield start,torch.tensor(ix)+start,[tok.encode(' '+x,add_special_tokens=False)[0] for x in values],[values.index(subset[i]) for i in ix],weights
def score(H,b,labels,betas,width):
 all_scores=[[] for _ in betas]
 sizes=[]
 for start,rows,ids,target,weight in groups(labels,width):
  vec=model.lm_head.weight[ids]
  sizes.append([len(rows),len(ids),len(set(ids))])
  for j,beta in enumerate(betas):
   logits=model.model.norm(H[rows]*beta+b)@vec.T
   assert torch.isfinite(logits).all()
   win=logits.eq(logits.amax(-1,keepdim=True))
   all_scores[j].append(float((weight*win[range(len(rows)),target]/win.sum(-1)).sum()))
 return all_scores,sizes
@torch.inference_mode()
def run(m,folder,dest):
 a=folder.parent.name;trial=int(folder.name)
 d=meta['attrs'][a];sample=o.data.RelationSample
 random.seed(123456+trial)
 rel=o.data.Relation(a,['{}'+d['suffix']],[],[sample(r['name'],r['answers'][a]) for r in refs if r['answers'][a] in d['values']],o.data.RelationProperties('factual','person',a,False,'MANY_TO_ONE',True))
 train,_=rel.split(5)
 def cached(**kw):
  key=hashlib.sha256(kw['prompt'].encode()).hexdigest()
  return o.F.Order1ApproxOutput(**torch.load(folder/(key+'.pt'),map_location='cpu',weights_only=True))
 o.F.order_1_approx=cached
 op=o.operators.JacobianIclMeanEstimator(mt=mt,h_layer=n-1)(train)
 check=load(folder/'reading.json')
 assert check['n_train_samples']==5 and check['template']==op.prompt_template
 excluded={x.subject for x in train.samples}
 build=[r['name'] for r in refs if r['name'] not in excluded]
 assert len(build)==len(set(build))==2995 and len(excluded)==5 and not set(d['test']).intersection(build+list(excluded))
 key=str.lower if m.startswith('glm') else str
 canon={key(x):x for x in d['values']}
 choice=defaultdict(Counter)
 for ref in refs:
  v=clean(raw[ref['name']][a][0])
  if v:choice[key(v)][v]+=1
 for k,c in choice.items():canon.setdefault(k,c.most_common(1)[0][0])
 labels=[canon.get(key(clean(raw[name][a][0]))) for name in build]
 names=build+d['test'];ids=[]
 for name in names:
  i,x=o.F.find_subject_token_index(mt=mt,prompt=op.prompt_template.format(name),subject=name)
  ids.append(x.input_ids[0,:i+1])
 common=min(map(len,ids))-1
 while common>0 and not all(torch.equal(t[:common],ids[0][:common]) for t in ids):common-=1
 assert common>0
 o.log('prefix',common,m,a,trial)
 H=torch.empty(len(ids),cfg.hidden_size)
 def grab(module,inp,res):
  nonlocal h
  h=o.F.untuple(res)
 h=None
 hook=model.model.layers[-1].register_forward_hook(grab)
 cache=model.model(input_ids=ids[0][None,:common],use_cache=True).past_key_values
 try:
  for size in sorted(set(map(len,ids))):
   ix=[j for j,t in enumerate(ids) if len(t)==size]
   for b in range(0,len(ix),32):
    rows=ix[b:b+32]
    past=deepcopy(cache)
    past.batch_repeat_interleave(len(rows))
    model.model(input_ids=torch.stack([ids[j][common:] for j in rows]),past_key_values=past,use_cache=True)
    H[rows]=h[:,-1]
 finally:hook.remove()
 WH=H@op.weight.T
 betas=sorted(map(float,check['read']))
 assert len(betas)==21
 o.log('scoring',m,a,trial)
 fits,sizes=score(WH[:2995],op.bias,labels,betas,2995)
 assert len(sizes)==1 and len(fits)==21
 vals=[s[0] for s in fits]
 best=max(range(len(vals)),key=lambda j:vals[j]);beta=betas[best]
 o.log('selected',beta,vals[best],m,a,trial)
 test=load(Path('full_read_v1',m+'.json'))[a]
 assert test['names']==d['test']
 test_scores,test_sizes=score(WH[2995:],op.bias,test['labels'],[beta],100)
 pred=mt.lm_head(WH[2995:]+op.bias).argmax(-1).tolist()
 hits=sum(tok.decode(i)==v for i,v in zip(pred,check['read']['1.0']))
 assert hits>=299,hits
 result=dict(model=m,attribute=a,trial=trial,excluded=sorted(excluded),reference_names=len(build),groups=sizes,grid=betas,group_BA=fits,selection_BA=vals,beta=beta,test_BA=test_scores[0],mean_BA=statistics.mean(test_scores[0]),test_sizes=test_sizes,parity=hits)
 tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(dest)
 o.log('completed',m,a,trial,beta,result['mean_BA'],hits)
def report():
 dest=OUT/'lre_reference.csv';tmp=dest.with_suffix('.tmp')
 with tmp.open('w') as f:
  w=csv.writer(f)
  w.writerow('model attribute trial reference_n valid_n beta selection_BA seed0 seed1 seed2 mean_BA parity'.split())
  for p in sorted(OUT.glob('lre_ref_*.json')):
   d=load(p);w.writerow([d[k] for k in ['model','attribute','trial','reference_names']]+[sum(r[0] for r in d['groups']),d['beta'],max(d['selection_BA']),*d['test_BA'],d['mean_BA'],d['parity']])
 tmp.replace(dest)
o.log('following',pid,started,torch.get_num_threads())
current=None;blocked=set()
while True:
 alive=started and started==stamp()
 for f in sorted(Path('read5/official_results').glob('*/*/*/reading.json'),key=lambda f:f.stat().st_mtime):
  folder=f.parent;m=folder.parents[1].name;a=folder.parent.name;trial=folder.name
  dest=OUT/f'lre_ref_{m}_{a}_{trial}.json'
  if dest.exists() or dest in blocked:continue
  try:
   o.log('start',m,a,trial)
   if m!=current:setup(m);current=m
   run(m,folder,dest);report()
  except Exception:traceback.print_exc();blocked.add(dest)
 if not alive:break
 time.sleep(45)
