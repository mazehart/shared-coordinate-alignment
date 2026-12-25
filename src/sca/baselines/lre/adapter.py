"""Fixed-block driver for evandez/relations@1b9ec3c. Run from lre_six_20261223."""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import os,sys,importlib.util,inspect,random,time,json,hashlib
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
sys.path[:0]=[str(artifact('lre_six_20261223')/d) for d in ('upstream/relations','deps')]
spec=importlib.util.spec_from_file_location("baukit",str(artifact('lre_six_20261223/upstream/baukit/baukit/nethook.py')))
bk=importlib.util.module_from_spec(spec);sys.modules['baukit']=bk;spec.loader.exec_module(bk)
from src import models,operators,editors,functional as F,data
from dataclasses import replace
class MT(models.ModelAndTokenizer):
 @property
 def lm_head(self):return torch.nn.Sequential(self.model.model.norm,self.model.lm_head)
models.determine_layers=lambda mt:tuple(range(len(mt.model.model.layers)))
models.determine_layer_paths=lambda mt,layers:[f'model.layers.{i%len(mt.model.model.layers)}' for i in layers]
models.maybe_prefix_eos=lambda mt,prompt:prompt
def log(*args):print(time.strftime('%F %T'),*args,flush=True)
def jac(fn,h,vectorize=True):
 with torch.enable_grad():
  h=h.detach().requires_grad_(True)
  z=fn(h)
  chunk=int(os.getenv('CHUNK','32'))
  J=torch.empty((z.numel(),h.numel()),device=h.device)
  for i in range(0,len(z),chunk):
   j=min(i+chunk,len(z))
   g=z.new_zeros((j-i,len(z)));g[:,i:j].fill_diagonal_(1)
   J[i:j]=torch.autograd.grad(z,h,g,retain_graph=j<len(z),is_grads_batched=True)[0]
 return J
# Transformers 5 DynamicCache updates in place. Restore the immutable prefix between calls.
src=inspect.getsource(F.order_1_approx)
assert src.count('torch.autograd.functional.jacobian(')==1
src=src.replace('torch.autograd.functional.jacobian(','jac(').replace('    # Now compute J and b.', '''    if past_key_values is not None:
        past_key_values.crop(-input_ids.shape[1])
''')
ctx=dict(vars(F),jac=jac)
exec(compile(src,'relations/src/functional.py:order_1_approx','exec'),ctx)
raw=ctx['order_1_approx']
def approx(**kwargs):
 key=hashlib.sha256(kwargs['prompt'].encode()).hexdigest()
 path=folder/(key+'.pt')
 if path.exists():return F.Order1ApproxOutput(**torch.load(path,map_location=kwargs['mt'].model.device,weights_only=True))
 log('estimating',key[:10])
 with sdpa_kernel(SDPBackend.MATH):a=raw(**kwargs)
 assert torch.isfinite(a.weight).all() and torch.isfinite(a.bias).all()
 args=dict(vars(a));args.update(inputs=None,logits=None)
 torch.save(args,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
 log('saved',key[:10])
 return a
F.order_1_approx=approx
def states(mt,layer,template,names):
 ids=[];pos=[]
 for name in names:
  i,x=F.find_subject_token_index(mt=mt,prompt=template.format(name),subject=name)
  ids.append(x.input_ids[0]);pos.append(i)
 def batches():
  for size in sorted(set(map(len,ids))):
   ix=[i for i,v in enumerate(ids) if len(v)==size]
   for k in range(0,len(ix),8):
    rows=ix[k:k+8]; yield rows,torch.stack([ids[i] for i in rows]),[pos[i] for i in rows]
 def forward(delta=None):
  H=torch.empty(len(ids),mt.model.config.hidden_size,device=mt.model.device)
  Z=torch.empty_like(H)
  for rows,x,idx in batches():
   def edit(output):
    h=F.untuple(output)
    ix=(range(len(rows)),idx)
    H[rows]=h[ix]
    if delta is not None:h[ix]+=delta[rows]
    return output
   with bk.Trace(mt.model,f'model.layers.{layer}',edit_output=edit),bk.Trace(mt.model,f'model.layers.{len(mt.model.model.layers)-1}') as end:
    mt.model.model(x,use_cache=False)
   Z[rows]=F.untuple(end.output)[:,-1]
  return H,Z
 return forward
def check():
 from transformers import LlamaConfig,LlamaForCausalLM
 model=LlamaForCausalLM(LlamaConfig(hidden_size=32,intermediate_size=64,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,vocab_size=100)).eval().requires_grad_(False)
 mt=MT(model,None)
 from transformers import BatchEncoding
 x=torch.arange(12)[None]
 with sdpa_kernel(SDPBackend.MATH):
  a=raw(mt=mt,prompt='',inputs=BatchEncoding({'input_ids':x}),h_layer=0,h_index=6)
  def run(h):
   def inject(output):
    F.untuple(output)[0,6]=h
    return output
   with bk.Trace(model,'model.layers.0',edit_output=inject),bk.Trace(model,'model.layers.2') as end:
    model(x,use_cache=False)
   return F.untuple(end.output)[0,-1]
  j=torch.autograd.functional.jacobian(run,a.h)
  torch.testing.assert_close(a.weight,j,atol=1e-5,rtol=1e-4)
  torch.testing.assert_close(a.z,run(a.h))
  log('CPU check passed',float((a.weight-j).abs().max()))
if __name__=='__main__' and sys.argv[1]=='check':check()
@torch.no_grad()
def task(mt,m,a,trial,meta):
 global folder
 d=meta['attrs'][a];layer=meta['layer']-1
 folder=Path('official_results',m,a,str(trial));folder.mkdir(parents=True,exist_ok=True)
 dest=folder/'result.json'
 if dest.exists():return
 random.seed(123456+trial)
 refs=json.loads((Path('..')/meta['reference_file']).read_text())['people']
 sample=data.RelationSample
 values=d['values']
 template='{}'+d['suffix']
 rel=data.Relation(a,[template],[],[sample(r['name'],r['answers'][a]) for r in refs if r['answers'][a] in values],data.RelationProperties('factual','person',a,False,'MANY_TO_ONE',True))
 train,_=rel.split(8)
 log(m,a,trial,'block',layer+1,'estimate',len(train.samples))
 op=operators.JacobianIclMeanEstimator(mt=mt,h_layer=layer)(train)
 log('operator',op.weight.shape,op.z_layer)
 names=d['test'];labels=[values[i] for i in d['labels']]
 assert not set(names)&{r.subject for r in train.samples}
 forward=states(mt,layer,op.prompt_template,names)
 H,Z=forward()
 def predicted(z):
  return [mt.tokenizer.decode(i) for i in mt.lm_head(z).argmax(-1).tolist()]
 orig=predicted(Z)
 out=dict(model=m,attribute=a,layer=layer+1,trial=trial,template=op.prompt_template,labels=labels,original=orig,read={},write={})
 for beta in torch.linspace(0,10 if m=='llama-8b' else 5,21).tolist():
  preds=predicted((H@op.weight.T)*beta+op.bias)
  expect=replace(op,beta=beta)(names[0],h=H[:1],k=1).predictions[0].token
  if expect!=preds[0]:log('batch rounding',beta,expect,preds[0])
  out['read'][beta]=preds
 svd=torch.svd(op.weight.cpu().float())
 svd=tuple(v.cuda() for v in svd)
 for seed in range(3):
  ix=[i for i in range(100*seed,100*seed+100) if F.is_nontrivial_prefix(orig[i],labels[i])]
  w=out['write'][seed]=dict(ix=ix,ranks={})
  if len(ix)<=8 or len(set(labels[i] for i in ix))<2:continue
  samples=[sample(names[i],labels[i]) for i in ix]
  pair=F.random_edit_targets(samples)
  donors=[ix[samples.index(pair[t])] for t in samples]
  w['donors']=donors
  call=states(mt,layer,op.prompt_template,[names[i] for i in ix])
  for k in range(0,512 if m=='llama-8b' else 320,8):
   editor=editors.LowRankPInvEditor(lre=op,rank=k,svd=svd)
   delta=(Z[donors]-Z[ix])@editor._low_rank_pinv.T
   _,edited=call(delta)
   w['ranks'][k]=predicted(edited)
   if k==0:torch.testing.assert_close(edited,Z[ix],rtol=.02,atol=.05)
  log('edits',seed,len(ix))
 tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(out));tmp.replace(dest)
 log('finished',m,a,trial)
if __name__=='__main__' and sys.argv[1]!='check':
 from sca import lm
 m=sys.argv[1];trial=int(sys.argv[2])
 meta=json.loads(Path('inputs',m+'.json').read_text())
 assert meta['layer']=={'llama-8b':8,'qwen3-8b':13,'glm4-9b':15}[m]
 torch.cuda.set_per_process_memory_fraction(.45)
 tok,model=lm.load(m,'float32')
 mt=MT(model,tok)
 for a in ['occupation','country','city','continent','domain','gender']:
  task(mt,m,a,trial,meta)
