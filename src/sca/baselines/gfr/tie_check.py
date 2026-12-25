"""Independently compare raw duplicated dot products and token-deduplicated scores."""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from sca.baselines.gfr.data import D,load,prepare
import torch
torch.set_num_threads(2)
m='glm4-9b'
a='domain'
d=next(d for d in prepare(m) if d['attribute']==a)
out=D/m/a
w=torch.load(out/'probe.pt',map_location='cpu',weights_only=True)
b=load(out/'draws.json')[0]
Z=d['x_test']@w['B'].t()@w['A'].t()+w['bias']
W=d['rows'][[d['ids'].index(i) for i in b['token_ids']]]
assert torch.equal(W[3],W[4])
scores=torch.nn.functional.normalize(Z[:100],dim=-1)@torch.nn.functional.normalize(W,dim=-1).T
print('raw',scores[81].tolist(),float(scores[81,3]-scores[81,4]))
print('official',b['winners'][81],b['credits'][81])
assert b['winners'][81]==[3,4] and b['credits'][81]==.5
assert torch.allclose(scores[:,3],scores[:,4],atol=1e-6)
for p in D.glob('*-?b/*/draws.json'):
    for draw in load(p):
        ids=draw['token_ids']
        for i,win in enumerate(draw['winners']):
            assert win==[k for k,t in enumerate(ids) if t==ids[win[0]]],(p,i)
print('verified all shared tokens')
