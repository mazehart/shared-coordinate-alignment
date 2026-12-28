"""Shared profile inputs, batching and scoring for attribute composition."""
import csv
import json
from collections import defaultdict

import torch

from common.paths import DATA_ROOT, RUNS, WIDTHS

RUN=RUNS
PROJECT=DATA_ROOT
M={'llama-8b':8,'qwen3-8b':13,'glm4-9b':15}
A=['gender','country','continent','occupation','domain','city','industry']
N=100
def load(p):return json.loads(p.read_text())
def widths(m):
    rows=list(csv.DictReader((WIDTHS).open()))
    w={}
    for a in A:
        r=[x for x in rows if x['model']==m and x['attribute']==a];assert len(r)==3
        k,={int(x['k_selected']) for x in r};assert 20<=k<=100;w[a]=k
    return w
def plan(m):
    old=load(RUN/'explore7/profile'/m/'result.json')
    assert old['k']==20 and old['seed']==0 and old['attrs']==A and old['layer']==M[m]
    meta=load(RUN/'lre_six_20261223/inputs'/f'{m}.json')
    basis=(RUN/meta['reference_file']).parent
    paths={a:(RUN/'industry_7/basis'/m if a=='industry' else basis)/f'{a}.pt' for a in A}
    targets=[x['target'] for x in old['rows']];carriers=[x['carrier'] for x in old['rows']]
    assert len(set(targets))==len(set(carriers))==N and not set(targets)&set(carriers)
    assert carriers==meta['attrs']['country']['test'][:N]
    assert all(x['candidate']==' '+x['target'] for x in old['rows'])
    assert all(x['profile'][a] in old['values'][a] for x in old['rows'] for a in A)
    states=torch.load(RUN/'explore7/profile'/m/'logp.pt',map_location='cpu',weights_only=True)
    for a in A:
        assert states['edited'][a].shape==(N,3,len(old['values'][a]))
        assert [old['values'][a][i] for i in states['target'][a].argmax(1).tolist()]==[x['profile'][a] for x in old['rows']]
        data=torch.load(paths[a],map_location='cpu',weights_only=True)
        assert data['dirs'][M[m]].shape[1]>=widths(m)[a] and data['values']==old['values'][a]
    assert states['name'].shape==(N,3,N)
    return old,paths,states,targets,carriers

def batch(ids,limit=12):
    groups=defaultdict(list)
    for i,x in enumerate(ids):groups[len(x)].append(i)
    for g in groups.values():
        for i in range(0,len(g),limit):yield g[i:i+limit]

@torch.inference_mode()
def score(model,ids,opts):
    dev=ids.device
    o=model.model(ids,use_cache=True);cache=o.past_key_values
    first=model.lm_head(o.last_hidden_state[:,-1]).log_softmax(-1)
    result=first[:,[t[0] for t in opts]].clone()
    for j,t in enumerate(opts):
        if len(t)==1:continue
        sub=model.model(torch.tensor([t[:-1]]*len(ids),device=dev),past_key_values=cache,use_cache=True)
        result[:,j]+=model.lm_head(sub.last_hidden_state).log_softmax(-1)[:,torch.arange(len(t)-1,device=dev),torch.tensor(t[1:],device=dev)].sum(1)
        cache.crop(-(len(t)-1))
    assert torch.isfinite(result).all()
    return result.cpu()

def save(p,z):
    t=p.with_suffix('.tmp');torch.save(z,t);t.replace(p)
