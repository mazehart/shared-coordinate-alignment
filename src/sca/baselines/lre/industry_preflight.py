"""CPU-only check of Industry references, held-out labels and RAVEL pair identities."""
from sca.layout import artifact
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import random
from pathlib import Path
from sca.baselines.lre.industry_write import MODELS, ROOT, load, pairing, r

for model, layer in MODELS.items():
    meta = load(ROOT.parent / 'inputs' / f'{model}.json')
    assert meta['layer'] == layer
    d = meta['attrs']['industry']
    refs = load(Path('..') / meta['reference_file'])['people']
    names = [ref['name'] for ref in refs]
    assert len(set(names)) == len(names) == 3000
    assert len(d['test']) == len(d['labels']) == 300
    assert not set(names).intersection(d['test'])
    qa = load(Path('../industry_7/qa') / model / 'all.json')
    assert qa['ended'] and all(qa['answers'][name]['industry'] for name in names)
    pred = load(Path('../industry_7/read') / model / 'predictions.json')
    assert pred['names'] == d['test'] and len(pred['labels']) == 300
    sample = r.data.RelationSample
    for trial in range(3):
        random.seed(123456+trial)
        rel = r.data.Relation('industry', ['{}'+d['suffix']], [],
            [sample(x['name'],x['answers']['industry']) for x in refs if x['answers']['industry'] in d['values']],
            r.data.RelationProperties('factual','person','industry',False,'MANY_TO_ONE',True))
        train,_ = rel.split(5)
        assert len({i.subject for i in train.samples}) == 5
    print(model, layer, 'values',len(d['values']),'pairs',
          [len(pairing(model,'industry',s,d)[0]) for s in range(3)])
