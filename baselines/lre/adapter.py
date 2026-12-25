"""Fixed-block driver for evandez/relations@1b9ec3c."""
# Upstream: evandez/relations@1b9ec3c (MIT) and davidbau/baukit@9d51abd nethook (MIT), vendored in third_party/.
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import os,sys,importlib.util,inspect,random,time,json,hashlib
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from common.paths import THIRD_PARTY
sys.path[:0]=[str(THIRD_PARTY/'relations')]
spec=importlib.util.spec_from_file_location("baukit",str(THIRD_PARTY/'baukit/baukit/nethook.py'))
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
