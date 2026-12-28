"""Rebuild anonymous paired agreement rates from the two judges' saved scores.

From code/ run python3 run.py --data-root ./data indirect-seven-report --check
to verify the packaged CSV. Omit --check to rebuild it. All rates include
abstentions in the denominator. Open answers can match both labels.
"""
import argparse
import csv
import io
import math
from collections import Counter
from itertools import product
from pathlib import Path

from common.paths import PROJECT, artifact

MODELS = ('llama-8b', 'qwen3-8b', 'glm4-9b')
ATTRS = ('country', 'city', 'continent', 'occupation', 'industry', 'domain', 'gender')
SEEDS = ('0', '1', '2')
QIDS = ('0', '1', '2')
JUDGES = {'Qwen3.6-27B': '', 'Olmo-3-7B-Instruct': 'olmo_'}
SCORES = ('before_original', 'after_original', 'before_target', 'after_target')
OUTPUT = PROJECT / 'results/indirect_seven.csv'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def metrics(counts):
    n = counts['n']
    row = {'n': n}
    for field in SCORES:
        row[field + '_hits'] = counts[field]
        row[field + '_pct'] = 100 * counts[field] / n
    for label in ('original', 'target'):
        row[label + '_gain_pp'] = 100 * (counts['after_' + label] - counts['before_' + label]) / n
    return row


def aggregate(records):
    groups = {key: Counter() for key in product(MODELS, ATTRS, SEEDS, JUDGES)}
    valid = set(product(MODELS, ATTRS, SEEDS))
    seen, questions = set(), Counter()
    for i, r in enumerate(records, 2):
        group = r['model'], r['attribute'], r['seed']
        if not r["key"] or r["key"] in seen or group not in valid:
            raise ValueError(f'Invalid group or duplicate key at row {i}')
        seen.add(r['key'])
        questions[group, r['qid']] += 1
        for judge, prefix in JUDGES.items():
            counts = groups[(*group, judge)]
            counts['n'] += 1
            for field in SCORES:
                score = r[prefix + field]
                if score not in ('0', '1'):
                    raise ValueError(f'Invalid binary score at row {i}')
                counts[field] += int(score)
    if questions != Counter({(g, q): 100 for g in product(MODELS, ATTRS, SEEDS) for q in QIDS}):
        raise ValueError('Expected 100 pairs per model, attribute, draw and question')
    return groups


def verify(records, expected, keys):
    found = set()
    for row in records:
        if row['qid'] != 'all':
            continue
        key = tuple(row[k] for k in keys)
        if key not in expected:
            continue
        if key in found or any(not math.isclose(float(row[k]), v, rel_tol=0, abs_tol=1e-9)
                               for k, v in expected[key].items()):
            raise ValueError(f'Inconsistent saved metrics for {key}')
        found.add(key)
    if found != set(expected):
        raise ValueError('Missing groups in the saved scores')


def build(root):
    groups = aggregate(read(root / 'pairs.csv'))
    keys = ('model', 'attribute', 'seed', 'judge')
    cells = {key: metrics(counts) for key, counts in groups.items()}
    verify(read(root / 'by_seed.csv'), cells, keys)
    # Balanced cells make the pooled rate equal to the unweighted attribute mean.
    means = {}
    for model, scope, judge in product((*MODELS, 'all'), ('macro6', 'macro7'), JUDGES):
        total = Counter()
        for (m, attr, _, j), counts in groups.items():
            if model in ('all', m) and j == judge and (scope == 'macro7' or attr != 'gender'):
                total.update(counts)
        means[model, scope, judge] = metrics(total)
    verify(read(root / 'summary.csv'), means, ('model', 'attribute', 'judge'))
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=[*keys, *next(iter(cells.values()))], lineterminator='\n')
    writer.writeheader()
    for key, values in cells.items():
        writer.writerow(dict(zip(keys, key), **values))
    return out.getvalue(), means


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=artifact('explore7/indirect_seven_olmo_v4'))
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    text, means = build(args.root)
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding='utf-8') != text:
            p.error('Packaged indirect_seven.csv is missing or differs from the saved scores')
    else:
        OUTPUT.write_text(text, encoding='utf-8')
    for (model, scope, judge), row in means.items():
        if scope == 'macro7':
            rates = ' '.join(f"{s}={row[s + '_pct']:.2f}%" for s in SCORES)
            print(model, judge, rates)


if __name__ == '__main__':
    main()
