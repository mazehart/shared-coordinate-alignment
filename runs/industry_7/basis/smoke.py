import torch,sys,os,tempfile,types
from prepare import *
from transformers import LlamaConfig,LlamaForCausalLM
torch.manual_seed(0)
assert not torch.cuda.is_available()
class Tokenizer:
 def encode(self,s,**kw):return [1+ord(x)%128 for x in s]
 def __call__(self,s,**kw):return dict(input_ids=self.encode(s))
def load_model(*a):
 return Tokenizer(),LlamaForCausalLM(LlamaConfig(vocab_size=160,hidden_size=208,intermediate_size=288,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=4)).eval().requires_grad_(False)
sys.modules['lm']=types.SimpleNamespace(load=load_model,start=lambda tok:'*')
with tempfile.TemporaryDirectory(dir='.') as tmp:
 dest=Path(tmp)/'test'
 dest.mkdir()
 names=['M'+chr(33+i) for i in range(100)]
 vals=['a','bc']
 people=[dict(name=n,answers={'industry':vals[i%2]},half=i//10) for i,n in enumerate(names[:20])]
 write(dest/'names.json',[dict(name=n) for n in names])
 write(dest/'list.json',dict(people=people,direction_names=names,attrs={'industry':dict(values=vals,wording='?',how='!')}))
 write(dest/'plan.json',dict(layer=1,new=names,seeds=[names]*3))
 os.environ['PLAN']=str(dest/'plan.json')
 for f,args in [('basis',f'--layers 1 --save 1 --attr industry --out {dest}/industry')]+[('write',f'--runs {dest} --layer 1 --names-file {dest}/names.json --k {k} --out {dest}/k{k}/all.pt') for k in [5,20,50]]:
  for k in [5,20,50]:(dest/f'k{k}').mkdir(exist_ok=True)
  sys.argv=[f,'--list',str(dest/'list.json')]+args.split()
  s='\n'.join(x for x in Path(f+'.py').read_text().splitlines() if 'assert os.environ' not in x and 'set_per_process_memory_fraction' not in x)
  exec(compile(s,f+'.py','exec'),{'__name__':'__main__'})
 import report
 report.BASE=Path(tmp)
 report.report('test')
 assert len((dest/'writing.csv').read_text().splitlines())==10
