from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from preprocessing.prepare_industry import *
import torch
def report(m):
 root=BASE/m;plan=load(root/'plan.json')
 rows=[]
 for k in [5,20,50]:
  d=root/f'k{k}';file=d/'all.pt'
  if not file.exists():continue
  z=torch.load(file,weights_only=True,map_location='cpu')
  if not z['ended']:continue
  assert z['names']==plan['new'] and z['k']==k and z['layer']==plan['layer']
  for s,names in enumerate(plan['seeds']):
   assert len(set(names))==len(names)==100
   ix=[z['names'].index(n) for n in names]
   p=z['logp']['industry'][ix]
   assert torch.isfinite(p).all()
   target=p[:,z['rows'].index(('none',None,None))].argmax(-1)
   reset=p[:,z['rows'].index(('average',None,None))].argmax(-1)
   vocab=z['values']['industry'];v=len(vocab)
   win=p[:,[z['rows'].index(('edit','industry',j)) for j in range(v)]].argmax(-1)
   hit=(win==torch.arange(v)[None,:]).double().mean().item()*100
   restored=win[torch.arange(len(ix)),target]
   rows.append([m,s,k,len(ix),v,hit,(reset==target).sum().item(),(restored==target).sum().item()])
   folder=d/f'seed{s}';folder.mkdir(exist_ok=True)
   torch.save(dict(z,names=names,seed=s,logp={'industry':p}),folder/'shard0.pt')
  print(k,rows[-3:])
 dest=root/('writing.csv' if len(rows)==9 else 'writing.partial.csv')
 temp=dest.with_suffix('.tmp')
 with temp.open('w',newline='') as h:
  w=csv.writer(h);w.writerow('model seed k n vocab hit_pct reset_pct word_pct'.split());w.writerows(rows)
 temp.replace(dest)
if __name__=='__main__':report(sys.argv[1])
