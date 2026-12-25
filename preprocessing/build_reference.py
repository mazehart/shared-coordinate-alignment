"""The list for every attribute: the 3,000 names spread most evenly in the identifying space at layer 16
(even_names.py run 01; 2026-11-19, the user: "你可以挑选第16层吧"; "3000个人"). No label chose them.
Values, from the model's own answers (all_answers.py run 01): an answer is cut at the first ". " or double space and
stripped; a person has a value when the two wordings agree; an attribute's values are the answers that at least 20
people of the list have (N = 20, the user). Halves: the list split at random (seed 0), only to say whether either half
gives the same subspace.

    python3 even_list.py <order.json> <all.json> --out <list.json>"""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import argparse
import collections
import json
import random
import re

ATTRS = ('gender', 'country', 'city', 'continent', 'occupation', 'domain')
clean = lambda s: re.split(r'\. |  ', s or '')[0].strip().rstrip('.').strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('order')
    parser.add_argument('answers')
    parser.add_argument('--layer', default='16')
    parser.add_argument('--size', type=int, default=3000)
    parser.add_argument('--n', type=int, default=20)
    parser.add_argument('--out')
    args = parser.parse_args()
    names = json.load(open(args.order))['order'][args.layer][-args.size:]
    d = json.load(open(args.answers))
    ans = d['answers']
    order = names[:]
    random.Random(0).shuffle(order)
    half = {n: i % 2 for i, n in enumerate(order)}
    people, attrs = [], {}
    for n in names:
        v = {a: clean(ans[n][a][0]) if clean(ans[n][a][0]) == clean(ans[n][a][1]) else None for a in ATTRS}
        people.append(dict(name=n, half=half[n], answers=v))
    for a in ATTRS:
        c = collections.Counter(p['answers'][a] for p in people if p['answers'][a])
        vals = sorted(v for v, k in c.items() if k >= args.n)
        attrs[a] = dict(wording=d['facts'][a]['wordings'][0], how=d['facts'][a]['how'], values=vals)
        print(f"{a:10s} {len(vals):3d} values, covering {sum(c[v] for v in vals)} of {len(people)} people")
    json.dump(dict(rule=__doc__, n=args.n, layer=args.layer, attrs=attrs, people=people, direction_names=list(ans)), open(args.out, 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
