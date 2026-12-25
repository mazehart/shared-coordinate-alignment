"""Extend the six fixed draws with the same Industry labels used in GFR write."""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from pathlib import Path
import json, random, torch
ROOT = artifact('lre_six_20261223/industry_ext')
RUNS = ROOT.parent.parent
def load(p):return json.loads(p.read_text())
def prepare(m):
    meta = load(ROOT.parent / 'inputs' / (m + '.json'))
    folder = RUNS/'industry_7'/'basis'/m
    src = load(folder/'list.json')
    old = load(RUNS/meta['reference_file'])
    refs = {p['name']:p['answers'] for p in src['people']}
    assert len(refs)==len(src['people'])==3000
    assert list(refs)==[p['name'] for p in old['people']]
    assert len(meta['attrs'])==6
    assert all(refs[p['name']][a]==p['answers'][a] for p in old['people'] for a in meta['attrs'])
    spec=src['attrs']['industry']
    test=meta['attrs']['country']['test']
    val=meta['attrs']['country']['val']
    assert val==random.Random(0).sample(list(refs),64)
    assert len(test)==300 and len(set(test))==294 and set(test).isdisjoint(refs)
    assert all(d['test']==test and d['val']==val for d in meta['attrs'].values())
    assert all(len(set(test[k:k+100]))==100 for k in (0,100,200))
    values=spec['values']
    suffix='\nQ: '+spec['wording']+' '+spec['how']+'\nA:'
    assert len(set(values))==len(values)
    z=torch.load(folder/'k20'/'all.pt',weights_only=True,map_location='cpu')
    assert z['ended'] and z['k']==20 and z['layer']==meta['layer'] and z['values']['industry']==values
    assert z['names']==list(dict.fromkeys(test))
    lp=z['logp']['industry'][:,z['rows'].index(('none',None,None))]
    assert lp.shape==(294,len(values)) and torch.isfinite(lp).all()
    by_name=dict(zip(z['names'],lp.argmax(-1).tolist()))
    labels=[by_name[n] for n in test]
    rng=random.Random(0)
    buckets=[[n for n in refs if n not in val and refs[n]['industry']==v] for v in values]
    assert min(map(len,buckets))>=2
    for group in buckets:rng.shuffle(group)
    donors=[g.pop() for g in buckets]
    order=list(range(len(values)))
    rng.shuffle(order)
    train_labels=[order[i%len(order)] for i in range(8)]
    train=[buckets[k].pop() for k in train_labels]
    assert len(set(val+donors+train))==64+len(values)+8
    meta['reference_file']=str((folder/'list.json').relative_to(RUNS))
    meta['attrs']['industry']=dict(values=values,suffix=suffix,train=train,val=val,donors=donors,test=test,labels=labels,train_labels=train_labels)
    dest=ROOT/'inputs'/(m+'.json')
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        assert load(dest)==meta
    else:
        dest.with_suffix('.tmp').write_text(json.dumps(meta,ensure_ascii=False,indent=1)+'\n')
        dest.with_suffix('.tmp').replace(dest)
    print(m,meta['reference_file'],len(values),sum(r['industry'] in values for r in refs.values()),len(labels),[len(set(labels[i:i+100])) for i in range(0,300,100)])
if __name__=='__main__':
    for m in ('llama-8b','qwen3-8b','glm4-9b'):prepare(m)
