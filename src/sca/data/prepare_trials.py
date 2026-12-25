"""CPU-only reproducible input manifest for a six-attribute LRE adaptation.

Run from runs/lre_six_20261223. Values, prompts, three test draws and original
candidate winners are taken without refiltering from the original experiment.
"""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from pathlib import Path
import random, json
import torch
ROOT = artifact('lre_six_20261223')
RUNS = ROOT.parent
MODELS = [('llama-8b', 8, '20261119'), ('qwen3-8b', 13, '20261120'), ('glm4-9b', 15, '20261121')]
ATTRS = ['country','city','continent','occupation','domain','gender']

def make(m,l,d):
    src = RUNS / f'subspace_even_{m}_{d}_01/list.json'
    testroot = RUNS / 'name_single_20261223_s012' / (m+'_edit_relations')
    li = json.loads(src.read_text())
    refs = {p['name']:p['answers'] for p in li['people']}
    assert len(refs) == len(li['people']) == 3000
    val = random.Random(0).sample(list(refs),64)
    valset = set(val)
    draws = json.loads((testroot/'plan.json').read_text())['seeds']
    test = sum(draws,[])
    assert len(set(test)) == 294 and not set(test).intersection(refs)
    ds = [torch.load(testroot / f'seed{i}/shard0.pt', weights_only=True, map_location='cpu') for i in range(3)]
    assert all(x['ended'] and x['layer']==l and x['names']==draws[i] and len(draws[i])==100 for i,x in enumerate(ds))
    assert set(ATTRS).issubset(li['attrs'])
    out = dict(model=m,layer=l,attrs={},reference_file=src.parent.name+'/list.json',
               test_source=str(testroot.relative_to(RUNS)),selection_seed=0)
    for a in ATTRS:
        spec=li['attrs'][a]
        values=spec['values']
        suffix="\nQ: "+spec['wording']+" "+spec['how']+"\nA:"
        assert all(x['values'][a]==values for x in ds)
        scores = torch.cat([x['logp'][a][:,x['rows'].index(('none',None,None))] for x in ds])
        assert scores.shape==(300,len(values)) and torch.isfinite(scores).all()
        labels = scores.argmax(1).tolist()
        assert len(set(zip(test,labels))) == len(set(test))
        # Use only reference people with a recorded two-wording agreement.
        # Randomize both the value order and its people, then cycle through
        # values for the 8 Jacobian examples. Reserve a different donor per value.
        rng=random.Random(0)
        buckets=[[n for n in refs if n not in valset and refs[n][a]==v] for v in values]
        for group in buckets: rng.shuffle(group)
        donors=[group.pop() for group in buckets]
        order=list(range(len(values)))
        rng.shuffle(order)
        train_labels=[order[i%len(order)] for i in range(8)]
        train=[buckets[k].pop() for k in train_labels]
        assert len(set(val+donors+train))==64+len(values)+8
        out['attrs'][a]=dict(values=values,suffix=suffix,train=train,val=val,
                            donors=donors,test=test,labels=labels,train_labels=train_labels)
        print(m,a,len(values),len(train),len(val),len(test))
    path=ROOT/'inputs'/(m+'.json')
    path.parent.mkdir(exist_ok=True)
    payload=json.dumps(out,ensure_ascii=False,indent=1)+'\n'
    if path.exists():
        assert path.read_text()==payload, 'Inputs changed, refusing to overwrite'
    else:
        path.with_suffix('.tmp').write_text(payload)
        path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
    for m,l,d in MODELS: make(m,l,d)
