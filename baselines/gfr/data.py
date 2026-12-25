"""Read the existing name-state cache and get target rows without running the LM."""
# Upstream: https://github.com/shauli-ravfogel/geometric-recall-neurips @ 7011b785877e855ed9d1b63c0ce10be1b7ae2038 (probe package).
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
D=artifact('gfr_matched/read')
R=RUNS
OLD=R/'lre_six_20261223'
IND=R/'industry_7'

from common.models import SUBJECTS
LAYERS={'llama-8b':8,'qwen3-8b':13,'glm4-9b':15}

def load(p):
    return json.loads(p.read_text())

def save(p,obj):
    temp=p.with_suffix('.json.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False))
    temp.replace(p)

def clean(x):
    return x.split('\n')[0].strip().rstrip('.').split('. ')[0].split('  ')[0].strip()

def prepare(m,industry_only=False):
    meta=load(OLD/'inputs'/f'{m}.json')
    ref=[p['name'] for p in load(R/meta['reference_file'])['people']]
    test=meta['attrs']['domain']['test']
    assert all(a['test']==test for a in meta['attrs'].values())
    assert len(ref)==len(set(ref))==3000 and len(test)==300 and len(set(test))==294
    assert set(ref).isdisjoint(test)
    l=meta['layer']
    states=np.load(OLD/'probe'/f'{m}.npz',allow_pickle=False)
    names=states['names'].tolist()
    index={n:i for i,n in enumerate(names)}
    assert len(index)==len(names)==3294 and names[:3000]==ref and set(test)<=index.keys()
    assert states['layer']==l==LAYERS[m]
    X=torch.from_numpy(states['x'])
    assert X.ndim==2 and X.shape[0]==3294 and X.dtype==torch.float32 and torch.isfinite(X).all()
    data={}
    if not industry_only:
        source,=R.glob(f'all_answers_{m}_*/all.json')
        raw=load(source)['answers']
        y=load(OLD/'full_read_v1'/f'{m}.json')
        validation=load(OLD/'reference_selection'/f'k_{m}.json')
        for a,d in meta['attrs'].items():
            assert y[a]['names']==test
            data[a]=(raw,d['values'],y[a]['labels'])
    ind=IND/'read'/m/'probe.json'
    if ind.is_file():
        z=load(ind)
        assert z['test']==test
        data['industry']=(load(IND/'qa'/m/'all.json')['answers'],z['fit'],z['y'])
    if not data:return
    model_dir=Path(SUBJECTS[m])
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    head_key='lm_head.weight'
    shard=load(model_dir/'model.safetensors.index.json')['weight_map'][head_key]
    with safe_open(model_dir/shard,framework='pt',device='cpu') as f:
        head=f.get_tensor(head_key)
    assert head.shape[1]==X.shape[1]
    key=str.lower if m.startswith('glm') else str
    for a,(raw,values,test_y) in data.items():
        choices=defaultdict(Counter)
        train=[clean(raw[n][a][0]) for n in ref]
        for v in train:
            if v:choices[key(v)][v]+=1
        canon={key(v):v for v in values}
        for k,c in choices.items():canon.setdefault(k,c.most_common(1)[0][0])
        train_y=[canon.get(key(v)) for v in train]
        assert len(test_y)==300 and [key(t or '') for t in test_y]==[key(clean(raw[n][a][0])) for n in test]
        ix=[i for i,t in enumerate(train_y) if t]
        if a!='industry':
            assert len(ix)==validation[a]['valid'] and len(set(filter(None,train_y)))==validation[a]['classes']
        vocab=sorted(set(filter(None,train_y+test_y)))
        token={v:tok.encode(' '+v,add_special_tokens=False)[0] for v in vocab}
        ids=sorted(set(token.values()))
        rows=head[ids].float().clone()
        assert torch.isfinite(rows).all() and rows.norm(dim=1).min()>0
        print(m,a,'layer',l,'train pool',len(ix),'train classes',len(set(filter(None,train_y))),'test valid',sum(bool(t) for t in test_y),'labels/ids',len(token),len(ids),flush=True)
        yield dict(model=m,attribute=a,layer=l,ref=ref,test=test,train_y=train_y,test_y=test_y,
                   x=X[:3000],x_test=X[[index[n] for n in test]],token=token,ids=ids,rows=rows)
if __name__=='__main__':
    torch.set_num_threads(3)
    for m in LAYERS:
        for d in prepare(m):pass
