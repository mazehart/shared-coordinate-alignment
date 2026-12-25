from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from sca.baselines.lre.adapter import *
from sca.baselines.lre import adapter as official
from sca import lm
import transformers,tempfile
for m in ('llama-8b','qwen3-8b','glm4-9b'):
 meta=json.loads(Path('inputs',m+'.json').read_text())
 d=meta['attrs']['occupation']
 tok=transformers.AutoTokenizer.from_pretrained(lm.path_of(m),local_files_only=True)
 cfg=transformers.AutoConfig.from_pretrained(lm.path_of(m),local_files_only=True)
 cfg.hidden_size=32;cfg.intermediate_size=64;cfg.num_hidden_layers=3
 cfg.num_attention_heads=4;cfg.num_key_value_heads=2;cfg.head_dim=8
 if hasattr(cfg,'layer_types'):cfg.layer_types=cfg.layer_types[:3]
 model=transformers.AutoModelForCausalLM.from_config(cfg).float().eval().requires_grad_(False)
 mt=MT(model,tok)
 template='{}'+d['suffix']
 train=data.Relation('occupation',[template],[],[data.RelationSample(n,d['values'][i]) for n,i in zip(d['train'][:2],d['train_labels'])],None)
 with tempfile.TemporaryDirectory() as tmp,torch.no_grad():
  official.folder=Path(tmp)
  op=operators.JacobianIclMeanEstimator(mt=mt,h_layer=0)(train)
  call=states(mt,0,op.prompt_template,d['test'][:2])
  h,z=call()
  p=replace(op,beta=2)(d['test'][0],h=h[:1],k=1)
  delta=(z.flip(0)-z)@editors.LowRankPInvEditor(lre=op,rank=5)._low_rank_pinv.T
  h1,z1=call(delta)
  torch.testing.assert_close(h,h1)
  assert torch.isfinite(z1).all() and not torch.equal(z,z1)
  log(m,'driver smoke passed')
