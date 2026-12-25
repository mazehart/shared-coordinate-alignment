"""Fixed-rank LRE editor on read5 caches only. Run from lre_six_20261223."""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import hashlib
import json
import random
import math
import statistics
from functools import lru_cache
import sys
from pathlib import Path


import torch
from sca.baselines.lre import read_adapter as r
from sca import lm
from sca.baselines.lre.paired_scoring import score

MODELS = {'llama-8b': 8, 'qwen3-8b': 13, 'glm4-9b': 15}
ATTRS = ('occupation', 'country', 'city', 'continent', 'domain', 'gender')
ROOT = Path('read5')
OUT = ROOT / 'write100'
RANK = 100


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def inputs(m, a, trial):
    meta = load(Path('inputs') / (m + '.json'))
    folder = ROOT / 'official_results' / m / a / str(trial)
    record = load(folder / 'reading.json')
    assert (record['model'], record['attribute'], record['trial'], record['layer'],
            record['n_train_samples']) == (m, a, trial, MODELS[m], 5)
    assert meta['layer'] == record['layer']
    d = meta['attrs'][a]
    names = d['test']
    assert len(names) == len(record['original']) == len(record['labels']) == 300
    assert [d['values'][i] for i in d['labels']] == record['labels']
    return meta, folder, record, d


def cached_operator(mt, m, a, trial):
    meta, folder, record, d = inputs(m, a, trial)
    refs = load(Path('..') / meta['reference_file'])['people']
    random.seed(123456 + trial)
    rel = r.data.Relation(a, ['{}' + d['suffix']], [],
        [r.data.RelationSample(x['name'], x['answers'][a]) for x in refs if x['answers'][a] in d['values']],
        r.data.RelationProperties('factual', 'person', a, False, 'MANY_TO_ONE', True))
    train, _ = rel.split(5)
    examples = [x.subject for x in train.samples]
    assert len(set(examples)) == 5 and not set(examples).intersection(d['test'])
    cache_keys = []

    def from_cache(**kwargs):
        key = hashlib.sha256(kwargs['prompt'].encode()).hexdigest()
        cache_keys.append(key)
        obj = torch.load(folder / (key + '.pt'), map_location=mt.model.device, weights_only=True)
        return r.F.Order1ApproxOutput(**obj)

    previous = r.F.order_1_approx
    try:
        r.F.order_1_approx = from_cache
        op = r.operators.JacobianIclMeanEstimator(mt=mt, h_layer=meta['layer']-1)(train)
    finally:
        r.F.order_1_approx = previous
    assert len(set(cache_keys)) == 5 and record['template'] == op.prompt_template
    return op, record, d['test'], examples, cache_keys



PROTOCOL = 'mdas512_target_pairs_full_string_v1'


@lru_cache(None)
def manifest(m):
    rows = load(ROOT / 'pairs' / (m + '.json'))
    assert set(rows) == set(ATTRS)
    return rows


def pairing(m, a, seed, d):
    groups = manifest(m)[a]
    assert len(groups) == 3 and groups[seed]
    pairs = groups[seed]
    offset = 100 * seed
    index = {name: offset+i for i,name in enumerate(d['test'][offset:offset+100])}
    assert len(index) == 100
    ix, donors = [], []
    for row in pairs:
        i, j = index[row['base']], index[row['source']]
        assert row['target'] and row['question'] == a and i != j
        assert d['values'][d['labels'][i]] == row['base_answer']
        assert d['values'][d['labels'][j]] == row['written_value'] == row['source_answer']
        assert row['base_answer'] != row['written_value']
        ix.append(i)
        donors.append(j)
    # A later MDAS job may still be in training. If available, require exact row parity.
    f = Path('mdas512') / m / a / f'seed{seed}.json'
    if f.exists():
        trial = load(f)['rows']
        actual = [dict(row, split=split) for split, group in trial.items()
                  for row in group if row['target']]
        assert len(actual) == len(pairs)
        for x,y in zip(pairs,actual):
            assert all(x[k] == y[k] for k in x), (m,a,seed,x,y)
    return pairs, ix, donors


def validate(m, a, trial):
    _, folder, record, d = inputs(m, a, trial)
    out = load(OUT / m / a / str(trial) / 'result.json')
    for key in ('model', 'attribute', 'trial', 'layer', 'n_train_samples', 'template', 'labels', 'original'):
        assert record[key] == out[key], key
    assert out['protocol'] == PROTOCOL and out['values'] == d['values']
    assert out['rank'] == RANK and out['names'] == d['test']
    assert len(set(out['cache_keys'])) == 5 and len(set(out['examples'])) == 5
    assert all((folder / (x + '.pt')).is_file() for x in out['cache_keys'])
    counts = []
    for seed in range(3):
        w = out['write'][str(seed)]
        pairs, ix, donors = pairing(m,a,seed,d)
        assert (ix,donors) == (w['ix'],w['donors'])
        assert len(w['rows']) == len(pairs) == w['n']
        hits = 0
        for pair, row in zip(pairs,w['rows']):
            assert all(row[k] == v for k,v in pair.items())
            lp = row['candidate_logp']
            assert len(lp)==len(d['values']) and all(map(math.isfinite,lp))
            assert row['pred_candidate'] == d['values'][lp.index(max(lp))]
            hits += row['pred_candidate'] == pair['written_value']
        assert hits == w['hits']
        counts.append((hits,len(pairs)))
    return counts


@torch.no_grad()
def write(mt, m, a, trial):
    op, record, names, examples, keys = cached_operator(mt, m, a, trial)
    layer = MODELS[m]-1
    _, z = r.states(mt, layer, op.prompt_template, names)()

    def predict(states):
        assert torch.isfinite(states).all()
        return [mt.tokenizer.decode(i) for i in mt.lm_head(states).argmax(-1).tolist()]

    assert predict(z) == record['original'], 'unedited predictions differ from read5'
    svd = tuple(t.to(z.device) for t in torch.svd(op.weight.cpu().float()))
    editor = r.editors.LowRankPInvEditor(lre=op, svd=svd, n_samples=1, n_new_tokens=1)
    assert editor.rank == RANK and torch.isfinite(editor._low_rank_pinv).all()
    out = {k: v for k, v in record.items() if k != 'read'}
    d = inputs(m,a,trial)[3]
    out.update(protocol=PROTOCOL, rank=RANK, examples=examples, names=names,
               cache_keys=keys, values=d['values'], write={})
    for seed in range(3):
        pairs, ix, donors = pairing(m,a,seed,d)
        delta = (z[donors] - z[ix]) @ editor._low_rank_pinv.T
        assert torch.isfinite(delta).all()
        lp = score(mt, MODELS[m], op.prompt_template, [names[i] for i in ix],
                   delta, d['values'])
        assert lp.shape == (len(pairs),len(d['values'])) and torch.isfinite(lp).all()
        rows = [dict(pair, pred_candidate=d['values'][j], candidate_logp=probs)
                for pair,j,probs in zip(pairs,lp.argmax(1).tolist(),lp.tolist())]
        hits = sum(row['pred_candidate']==row['written_value'] for row in rows)
        out['write'][seed] = dict(ix=ix, donors=donors, rows=rows, n=len(rows), hits=hits)
        r.log('paired',m,a,trial,seed,hits,len(rows))
    save(OUT / m / a / str(trial) / 'result.json', out)
    r.log('completed', m, a, trial, validate(m, a, trial))


def main(arg):
    if arg == 'check':
        for m in MODELS:
            for a in ATTRS:
                for trial in range(3):
                    d = inputs(m,a,trial)[3]
                print(m,a,[len(pairing(m,a,s,d)[0]) for s in range(3)])
        return
    if arg == 'verify':
        counts = {f'{m}/{a}/{t}': validate(m, a, t) for m in MODELS for a in ATTRS for t in range(3)}
        summary = {}
        for m in MODELS:
            for a in ATTRS:
                trials = [counts[f'{m}/{a}/{t}'] for t in range(3)]
                sizes = [n for h,n in trials[0]]
                assert all([n for h,n in t] == sizes for t in trials)
                rates = [100*statistics.mean(h/n for h,n in chunk) for chunk in zip(*trials)]
                summary[f'{m}/{a}'] = dict(n=sizes, seed_pct=rates, mean_pct=statistics.mean(rates),
                                            sd_pct=statistics.stdev(rates))
        save(OUT / 'complete.json', dict(protocol=PROTOCOL, rank=RANK, groups=len(counts),
                                         trial_hit_counts=counts, summary=summary))
        return
    assert arg in MODELS
    pending = []
    for a in ATTRS:
        for t in range(3):
            inputs(arg, a, t)
            if (OUT / arg / a / str(t) / 'result.json').exists():
                validate(arg, a, t)
            else:
                pending.append((a, t))
    if pending:
        torch.cuda.set_per_process_memory_fraction(.45)
        tok, model = lm.load(arg, 'float32')
        mt = r.MT(model, tok)
        for a, t in pending:
            write(mt, arg, a, t)


if __name__ == '__main__':
    main(sys.argv[1])
