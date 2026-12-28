"""Run from code/ with PYTHONPATH=. python -m tools.indirect_six_report.

Use --country-update to audit v2 against v1 before writing any v2 reports.

Rates are percentages. Preference is target minus original agreement. Switch
requires original only before and target only after. Both and neither are ties.
Samples count name-attribute draws, n counts questions. Each of six open
attributes contributes equally to macro6 because their denominators are equal.
Direct strata exclude unavailable caches and disagreements on the original.
Switch rates use all paired questions.
Judge diagnostics count occurrences, without modifying any scores.
"""
import argparse
import csv
from collections import defaultdict
from itertools import product
from pickle import UnpicklingError

from common.paths import WIDTHS, artifact

ROOT = artifact('explore7/indirect_six_v1')
MODELS = {'llama-8b': 8, 'qwen3-8b': 13, 'glm4-9b': 15}
OLD = ('city', 'country', 'occupation')
ATTRS = OLD + ('continent', 'industry', 'domain')
SEEDS = ('0', '1', '2')
JUDGES = {'': 'Qwen3.6-27B', 'olmo_': 'Olmo-3-7B-Instruct'}
FIELDS = ('before_target', 'after_target', 'before_original', 'after_original')
IDENT = ('model', 'seed', 'attribute', 'name')
REQUIRED = set(IDENT + ('key', 'layer', 'k', 'original', 'target', 'qid', 'question',
                        'instruction', 'before_answer', 'after_answer'))
REQUIRED.update(p + f for p in JUDGES for f in FIELDS)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(path, rows, fields=None):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def validate(rows):
    widths = {(r['model'], r['seed'], r['attribute']): r['k_selected'] for r in read(WIDTHS)}
    groups, names, prompts, keys = defaultdict(dict), defaultdict(set), {}, set()
    check(len(rows) == 16200, ('expected 16200 rows', len(rows)))
    for r in rows:
        check(REQUIRED <= r.keys() and None not in r and None not in r.values(),
              ('missing or malformed fields', REQUIRED - r.keys(), r.get('key')))
        m, s, a, name = sample = tuple(r[f] for f in IDENT)
        q = r['qid']
        check(m in MODELS and s in SEEDS and a in ATTRS and q in SEEDS, sample)
        check(str(MODELS[m]) == r['layer'] and r['k'] == widths[m, s, a], ('layer/width', sample))
        check(all(r[f].strip() for f in ('name','original','target','question','instruction','key')), sample)
        check(r['original'].casefold() != r['target'].casefold(), ('same target', sample))
        check(r['key'] not in keys and q not in groups[sample], ('duplicate', sample, q))
        keys.add(r['key'])
        prompt = r['question'], r['instruction']
        check(prompts.setdefault((a, q), prompt) == prompt, ('inconsistent prompt', a, q))
        for p in JUDGES:
            for f in FIELDS:
                x = float(r[p + f])
                check(x in (0, 1), ('invalid score', sample, q, p + f))
                r[p + f] = int(x)
        groups[sample][q] = r
        names[m, s, a].add(name)
    check(len(groups) == 5400, ('expected 5400 groups', len(groups)))
    for m, s, a in product(MODELS, SEEDS, ATTRS):
        check(len(names[m, s, a]) == 100 and names[m, s, a] == names[m, s, 'city'],
              ('expected same 100 names', m, s, a))
    for sample, g in groups.items():
        check(len(g) == 3 and len({(r['original'], r['target']) for r in g.values()}) == 1,
              ('inconsistent qids or targets', sample))
    return groups


def metrics(rows, prefix):
    n = len(rows)
    bt, at, bo, ao = ([r[prefix + f] for r in rows] for f in FIELDS)
    b, t, o, u = map(sum, (bt, at, bo, ao))
    switch = sum(not x and y and z and not w for x, y, z, w in zip(bt, at, bo, ao))
    both_before = sum(x*y for x,y in zip(bt,bo))
    both_after = sum(x*y for x,y in zip(at,ao))
    counts = dict(before_target=b, after_target=t, before_original=o, after_original=u,
                  before_target_only=b-both_before, after_target_only=t-both_after,
                  before_original_only=o-both_before, after_original_only=u-both_after,
                  before_both=both_before, after_both=both_after, switch=switch)
    differences = dict(target_gain=t-b, original_gain=u-o, before_preference=b-o,
                       after_preference=t-u, preference_gain=t-u-b+o,
                       bidirectional_gain=(t-b+o-u)/2)
    return dict(n=n, **{k+'_hits': v for k,v in counts.items()},
                **{k+'_pct': round(100*v/n, 6) for k,v in counts.items()},
                **{k+'_pp': round(100*v/n, 6) for k,v in differences.items()})


def summarize(rows, split=(), macro=False):
    bins = defaultdict(list)
    for r in rows:
        a = r['attribute']
        for label in ([a, 'macro6'] if macro else [a]):
            bins[(r['model'], label) + tuple(r[f] for f in split)].append(r)
    result = []
    for (m, a, *key), g in sorted(bins.items()):
        for prefix, judge in JUDGES.items():
            result.append(dict(model=m, attribute=a, judge=judge, **dict(zip(split, key)),
                               samples=len({tuple(r[f] for f in IDENT) for r in g}),
                               **metrics(g, prefix)))
    return result


def judge_agreement(rows):
    bins = defaultdict(list)
    for r in rows:
        bins[r['model'], r['attribute']].append(r)
    result = []
    for (m, a), group in sorted(bins.items()):
        for when, value in product(('before', 'after'), ('original', 'target')):
            score = when + '_' + value
            other = 'olmo_' + score
            agree = sum(r[score] == r[other] for r in group)
            row = dict(model=m, attribute=a, condition=when, evaluated_value=value,
                       n=len(group), agree_n=agree, agreement_pct=round(100*agree/len(group), 6))
            answers = [(r, r[when+'_answer'].strip().casefold()) for r in group]
            for label, cases in (
                ('empty', [r for r, text in answers if not text]),
                ('exact_label', [r for r, text in answers if text == r[value].strip().casefold()]),
            ):
                row[label+'_n'] = len(cases)
                row[label+'_qwen_positive_n'] = sum(r[score] for r in cases)
                row[label+'_olmo_positive_n'] = sum(r[other] for r in cases)
            result.append(row)
    return result


def legacy(rows):
    old = [r for r in rows if r['attribute'] in OLD]
    result = []
    path = artifact('explore7/semantic_qwen27b/pairs.csv')
    if path.is_file():
        def uid(r):
            return tuple(r[f] for f in IDENT + ('qid',))
        source = read(path)
        index = {uid(r): r for r in source}
        check(len(source) == len(index) == 8100, 'invalid historical pairs.csv')
        for r in old:
            prior = index.get(uid(r))
            diff = ['missing'] if prior is None else [
                f for f in ('question','layer','k','target','original','before_answer','after_answer')
                if r[f] != prior[f]]
            if prior:
                if r['instruction'] != prior.get('instruction','Give one specific example in a short phrase.'):
                    diff.append('instruction')
                for p, suffix in (('', 'match'), ('olmo_', 'olmo')):
                    for when in ('before', 'after'):
                        f = p + when + '_target'
                        if r[f] != int(prior[when+'_'+suffix]):
                            diff.append(f)
            if diff:
                result.append(dict(check='pair', model=r['model'], seed=r['seed'],
                                   attribute=r['attribute'], detail=r['key']+' '+','.join(diff)))
    else:
        result.append(dict(check='unavailable', model='', seed='', attribute='', detail=str(path)))
    return result or [dict(check='matched', model='', seed='', attribute='', detail=f'{len(old)} pairs')]


def country_update(root):
    """Compare raw CSV fields before validate() converts score strings to ints."""
    from experiments.indirect_country import QUESTION

    old_question = "What is the capital of this person's country of birth?"
    check(QUESTION.strip() and QUESTION != old_question, 'expected a new country question')
    scores = {p + f for p in JUDGES for f in FIELDS}
    editable = scores | {'question', 'before_answer', 'after_answer'}

    def load_pairs(path):
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f, strict=True)
            fields = reader.fieldnames or []
            check(len(fields) == len(set(fields)) and set(fields) == REQUIRED | {'scoring'},
                  ('unexpected pairs.csv columns', path, fields))
            rows = list(reader)
        check(len(rows) == 16200, ('expected 16200 rows', path, len(rows)))
        for r in rows:
            check(None not in r and None not in r.values() and r['scoring'] == 'semantic',
                  ('malformed pair', path, r.get('key')))
            check(all(r[f] in ('0', '1') for f in scores), ('invalid score', path, r['key']))
        return rows

    previous = load_pairs(ROOT/'pairs.csv')
    rows = load_pairs(root/'pairs.csv')
    prior = {r['key']: r for r in previous}
    check(len(prior) == len(previous) and prior.keys() == {r['key'] for r in rows},
          'duplicate, missing or unexpected pair keys')
    updated = 0
    for row in rows:
        key = row['key']
        old = prior[key]
        changed = {k for k in old if row[k] != old[k]}
        if old['attribute'] == 'country' and old['qid'] == '2':
            check(old['question'] == old_question and row['question'] == QUESTION,
                  ('unexpected country question', key, old['question'], row['question']))
            check(changed <= editable, ('protected fields changed', key, changed - editable))
            updated += 1
        else:
            check(not changed, ('unexpected change outside country qid 2', key, changed))
    unchanged = len(rows) - updated
    check((unchanged, updated) == (15300, 900), ('country update counts', unchanged, updated))
    detail = f'{unchanged} unchanged / {updated} updated'
    return rows, [dict(check='matched', model='', seed='', attribute='country', detail=detail)]


def load_cache(m, s):
    import torch
    folder = 'selected_direct' if s == '0' else 'interference_rep'+s
    return torch.load(artifact(f'explore7/{folder}/{m}.pt'), map_location='cpu', weights_only=True)


def direct(groups):
    import math
    audit, matched = [], []
    for m,s in product(MODELS, SEEDS):
        try:
            z = load_cache(m, s)
            check(z['ended'] and z['model'] == m and int(z['seed']) == int(s)
                  and z['layer'] == MODELS[m] and len(set(z['names'])) == len(z['names']) == 100,
                  'cache metadata mismatch')
            ids = {name:i for i,name in enumerate(z['names'])}
            error = ''
        except (OSError, ImportError, RuntimeError, ValueError, KeyError, EOFError,
                UnpicklingError, TypeError) as exc:
            error = repr(exc)
        for a in ATTRS:
            hits = valid = mismatches = missing = 0
            examples = []
            for (model,seed,attr,name), g in groups.items():
                if (model,seed,attr) != (m,s,a):
                    continue
                r = g['0']
                if error:
                    missing += 1
                    continue
                try:
                    k = int(r['k'])
                    check(k in z['k'][a], 'width unavailable')
                    v, labels = z['values'][a], z['rows'][a]
                    ix = labels.index(('replace', k if s == '0' else a, v.index(r['target'])))
                    base = labels.index(('none', 0, -1))
                    def top(j):
                        scores = z['logp'][a][ids[name], j].tolist()
                        check(len(scores) == len(v) and all(map(math.isfinite, scores)), 'invalid scores')
                        return v[scores.index(max(scores))]
                    original = top(base)
                    if original != r['original']:
                        mismatches += 1
                        examples.append(f"{name} {original} vs {r['original']}")
                        continue
                    hit = top(ix) == r['target']
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    missing += 1
                    examples.append(f'{name} {exc}')
                    continue
                hits += hit
                valid += 1
                matched.extend(dict(row, direct='hit' if hit else 'miss') for row in g.values())
            audit.append(dict(model=m, seed=s, attribute=a, matched=valid, direct_hits=hits,
                              direct_pct=round(100*hits/valid,6) if valid else '',
                              original_mismatch=mismatches, unavailable=missing,
                              detail=error or ' | '.join(examples[:3])))
    return audit, matched


def main(country=False):
    root = artifact('explore7/indirect_six_v2') if country else ROOT
    if country:
        rows, audit = country_update(root)
    else:
        rows = read(root/'pairs.csv')
    groups = validate(rows)
    summary = summarize(rows, macro=True)
    by_seed = summarize(rows, ('seed',), True)
    if not country:
        audit = legacy(rows)
    save(root/'summary.csv', summary)
    save(root/'by_seed.csv', by_seed)
    save(root/'by_qid.csv', summarize(rows, ('qid',)))
    save(root/'judge_agreement.csv', judge_agreement(rows))
    save(root/'by_label.csv', summarize(rows, ('target',)))
    save(root/'audit.csv', audit)
    print('Country update audit:' if country else 'Legacy audit:', audit[0], 'rows:', len(audit))
    cache, matched = direct(groups)
    save(root/'direct_audit.csv', cache)
    pooled = []
    for m,a in product(MODELS, ATTRS):
        group = [r for r in cache if (r['model'],r['attribute']) == (m,a)]
        sums = {k: sum(r[k] for r in group)
                for k in ('matched','direct_hits','original_mismatch','unavailable')}
        n = sums['matched']
        pooled.append(dict(model=m, attribute=a, **sums,
                           direct_pct=round(100*sums['direct_hits']/n, 6) if n else ''))
    save(root/'direct_summary.csv', pooled)
    strata = summarize(matched, ('direct',))
    save(root/'by_direct.csv', strata, fields=['model','attribute','judge','direct','samples',
                                             *metrics(rows[:1], '')])
    print('Matched direct trials:', len(matched)//3, 'of', len(groups),
          'original mismatches:', sum(r['original_mismatch'] for r in cache))
    print('Reports:', root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--country-update', action='store_true',
                        help='verify the 900 country qid 2 updates and report on indirect_six_v2')
    main(country=parser.parse_args().country_update)
