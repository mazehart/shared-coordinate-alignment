"""Add the industry row with the same protocol as the six factual tasks.
Run via run.sh or watch.py in runs/industry_7/read, CPU only.
"""
import ast
import csv
import json
import os
import statistics
import sys
from collections import Counter,defaultdict
from pathlib import Path

assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import numpy as np

D=Path(__file__).resolve().parent
R=Path(os.environ['SCA_PROJECT_ROOT']).expanduser()/'runs' if os.environ.get('SCA_PROJECT_ROOT') else D.parents[1]
OLD=R/'lre_six_20261223'
models=('llama-8b','qwen3-8b','glm4-9b')
m,stage=sys.argv[1:3]
assert m in models
assert stage in ('probe','matching')
smoke='--check-domain' in sys.argv
attr='domain' if smoke else 'industry'
out=D/('check' if smoke else '.')/m
out.mkdir(parents=True,exist_ok=True)

def load(p):
    return json.loads(p.read_text())

def save(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False))
    tmp.replace(p)

def write_csv(p,rows):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)

def clean(x):
    return x.split('\n')[0].strip().rstrip('.').split('. ')[0].split('  ')[0].strip()

def ba(y,p):
    count=Counter(filter(None,y));assert count and len(p)==len(y)
    hits=Counter(t for t,r in zip(y,p) if t and t==r)
    return 100*statistics.mean(hits[t]/n for t,n in count.items())

meta=load(OLD/'inputs'/f'{m}.json')
layer=meta['layer']
basis=(R/meta['reference_file']).parent if smoke else D.parent/'basis'/m
refs=load(basis/'list.json')
people=refs['people']
names=[p['name'] for p in people]
fit=refs['attrs'][attr]['values']
assert len(fit)>=2
test=meta['attrs']['domain']['test']
assert all(x['test']==test for x in meta['attrs'].values())
assert len(set(names))==len(names)==3000 and not set(test).intersection(names)
assert len(test)==300 and len(set(test))==294
states=np.load(OLD/'probe'/f'{m}.npz',allow_pickle=False)
X=states['x']
pool=states['names'].tolist()
assert states['layer']==layer and pool[:3000]==names
index={n:i for i,n in enumerate(pool)}
x_test=X[[index[n] for n in test]]
if smoke:
    full=load(next(R.glob(f'all_answers_{m}_*/all.json')))
else:
    full=load(D.parent/'qa'/m/'all.json')
    assert full['ended']
raw=full['answers']
key=str.lower if m.startswith('glm') else str
def canonical(labels,additional):
    canon={key(v):v for v in fit}
    assert len(canon)==len(fit)
    choices=defaultdict(Counter)
    for v in additional:
        if v: choices[key(v)][v]+=1
    for k in sorted(choices):
        canon.setdefault(k,choices[k].most_common(1)[0][0])
    return [canon.get(key(v)) for v in labels],list(canon.values())
train_strings=[clean(raw[n][attr][0]) for n in names]
train_y,_=canonical(train_strings,train_strings)
test_strings=[clean(raw[n][attr][0]) for n in test]
test_y,torder=canonical(test_strings,(clean(v) for p in raw.values() for v in p[attr]))
if smoke:assert test_y==load(OLD/'full_read_v1'/f'{m}.json')[attr]['labels']
splits=[slice(s*100,(s+1)*100) for s in range(3)]

def probe():
    from sklearn.linear_model import SGDClassifier
    import sklearn
    assert sklearn.__version__=='1.4.2'
    source=OLD/'upstream/ravel/src/methods/linear_adversarial_probe.py'
    factory,=[x for x in ast.parse(source.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='init_sgd_classifier']
    env={'SGDClassifier':SGDClassifier}
    exec(compile(ast.Module(body=[factory],type_ignores=[]),str(source),'exec'),env)
    train=[i for i,s in enumerate(people) if s['answers'].get(attr) in fit]
    labels=[fit.index(people[i]['answers'][attr]) for i in train]
    assert len(set(labels))==len(fit)
    np.random.seed(0)
    clf=env['init_sgd_classifier']()
    clf.fit(X[train],np.array(labels))
    pred=[fit[i] for i in clf.predict(x_test)]
    assert np.isfinite(clf.coef_).all()
    if smoke: assert pred==load(OLD/'full_read_v1'/f'{m}.json')[attr]['probe']
    probe_scores=[ba(test_y[sl],pred[sl]) for sl in splits]
    np.savez(out/'classifier.npz',coef=clf.coef_,intercept=clf.intercept_,classes=clf.classes_,values=fit)
    coverage=[]
    fit_keys={key(v) for v in fit}
    all_seen={key(clean(v)) for n in names for v in raw[n][attr]}-{''}
    assert fit_keys<=all_seen
    for seed,sl in enumerate(splits):
        ys=[key(v) for v in test_y[sl] if v]
        count=Counter(ys)
        coverage.append(dict(model=m,attribute=attr,seed=seed,valid=len(ys),empty=100-len(ys),
            in_fit=sum(v in fit_keys for v in ys),in_reference_only=sum(v in all_seen-fit_keys for v in ys),unseen=sum(v not in all_seen for v in ys),
            classes=len(count),fit_classes=len(count.keys()&fit_keys),reference_only_classes=len(count.keys()&(all_seen-fit_keys)),unseen_classes=len(count.keys()-all_seen)))
    write_csv(out/'coverage.csv',coverage)
    print(m,attr,'reference_N',len(train),'V',len(fit),'probe',probe_scores,statistics.mean(probe_scores))
    save(out/'probe.json',dict(fit=fit,reference_N=len(train),test=test,y=test_y,pred=pred,BA=probe_scores))

def encode_words(values):
    import torch
    if smoke:
        blobs=[np.load(OLD/z/f'words_{m}.npz') for z in ('reference_selection','full_read_v1')]
        cache={v:h for b in blobs for v,h in zip(b['values'],b['x'])}
        return torch.tensor(np.stack([cache[v] for v in values])).double()
    from transformers import AutoTokenizer,AutoConfig,AutoModelForCausalLM
    sys.path.insert(0,str(R.parent/'src'))
    from sca.models import SUBJECTS
    path=SUBJECTS[m]
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    cfg=AutoConfig.from_pretrained(path,local_files_only=True)
    cfg.num_hidden_layers=layer+1
    if getattr(cfg,'layer_types',None):cfg.layer_types=cfg.layer_types[:layer+1]
    model=AutoModelForCausalLM.from_pretrained(path,config=cfg,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').model.eval()
    prefix=(tok.bos_token or '\n')+' '
    ids=[tok(prefix+v,add_special_tokens=False)['input_ids'] for v in values]
    order=sorted(range(len(ids)),key=lambda j:len(ids[j]))
    x=torch.empty((len(ids),cfg.hidden_size),dtype=torch.float32)
    for i in range(0,len(ids),128):
        ix=order[i:i+128];n=max(len(ids[j]) for j in ix)
        b=torch.tensor([ids[j]+[0]*(n-len(ids[j])) for j in ix])
        h=model(b,output_hidden_states=True,use_cache=False).hidden_states[layer]
        x[ix]=h[range(len(ix)),[len(ids[j])-1 for j in ix]]
    assert torch.isfinite(x).all()
    np.savez(out/'words.npz',x=x.numpy(),values=values,layer=layer)
    return x.double()

def matching():
    import torch
    t=torch.load(basis/f'{attr}.pt',map_location='cpu',weights_only=True)
    assert t['values']==fit and set(t['names'])<=set(names)
    U=t['dirs'][layer][:,:100].double()
    assert U.shape[1]==100
    center=torch.from_numpy(X[[index[n] for n in t['names']]]).double().mean(0)@U
    center[:50]=t['place'][layer][:,:50].double().mean(0)
    known=sorted(set(filter(None,train_y)))
    test_labels=set(filter(None,test_y))
    order=list(dict.fromkeys(fit+known+[v for v in torder if v in test_labels]))
    words=encode_words(order)
    projected=words@U
    train_z=torch.from_numpy(X[:3000]).double()@U-center
    C=projected[[order.index(v) for v in known]]-words[:len(fit)].mean(0)@U
    ref_ix=[j for j,v in enumerate(train_y) if v]
    ids=np.array([known.index(train_y[i]) for i in ref_ix])
    counts=np.bincount(ids)
    H=train_z[ref_ix]
    S=H[:,:4]@C[:,:4].T;curve=[]
    for j in range(4,100):
        S.addr_(H[:,j],C[:,j])
        win=S.argmax(1).numpy()
        curve.append(float(100*np.mean(np.bincount(ids[win==ids],minlength=len(known))/counts)))
    k=int(np.argmax(curve))+5
    if smoke:
        prev=load(OLD/'reference_selection'/f'k_{m}.json')[attr]
        assert prev['k']==k,(prev['k'],k)
    save(out/'k.json',{attr:dict(k=k,valid=len(ids),classes=len(known),curve=curve)})
    test_z=torch.from_numpy(x_test).double()@U-center
    projected-=projected[:len(fit)].mean(0)
    probe_result=load(out/'probe.json')
    assert probe_result['test']==test and probe_result['fit']==fit and probe_result['y']==test_y
    rows=[];preds=[]
    for seed,sl in enumerate(splits):
        lab=test_y[sl]
        v=[word for word in torder if word in set(lab)]
        assert set(v)==set(filter(None,lab))
        signals=projected[[order.index(word) for word in v]]
        s=(test_z[sl,None,:]*signals[None,:,:]).cumsum(2)[:,:,k-1]
        assert torch.isfinite(s).all()
        p=[v[x] for x in s.argmax(1).tolist()]
        preds.extend(p)
        rows.append(dict(model=m,attribute=attr,seed=seed,N=sum(bool(y) for y in lab),V=len(v),probe=ba(lab,probe_result['pred'][sl]),ours=ba(lab,p)))
    save(out/'predictions.json',dict(names=test,labels=test_y,k=k,predictions=preds))
    write_csv(out/'by_seed.csv',rows)
    scores=[r['ours'] for r in rows]
    result=dict(model=m,attribute=attr,reference_N=len(ids),reference_classes=len(known),k=k,seed0=scores[0],seed1=scores[1],seed2=scores[2],BA=statistics.mean(scores),SD=statistics.stdev(scores))
    print('completed',result)
    write_csv(out/'reading.csv',[result])

if stage=='probe':
    probe()
else:
    import torch
    with torch.inference_mode():matching()
