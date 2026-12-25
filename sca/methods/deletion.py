"""Read the deletion the way it acts: does removing one attribute's directions remove the differences between people in
that attribute's answer, and keep them in the others?

The deletion takes away the differences between people along V and keeps what every name shares; so the reading is the
same thing in the answer. For a person and an attribute, the score of each option v is the one step two's subspaces were
found with (attribute_even.py): log P(the whole of ' v' after the prompt), and the mean over the options is taken out.
A person's difference = their scores minus the mean over all the people (difference_readout_report.py). Saved here: every person's log P of every option, untouched and after every deletion; no person is chosen by their answer.

Deletions (as subspace_ablation.py / first_order_check.py; the mean kept, every token of the name, one layer at a time):
each attribute's first k directions, k random identifying directions (seed = layer), the k directions along which all
names differ most, and the whole identifying part; k = 1, 2, 5, 10, 20, 50, 100, 200. Layers: --layers, default 8 and 12,
the two layers where the amount each set moves the names is known from saved data (first_order_check.py, (3)).
People: the 100 names of subspace_ablation.py (not on the 3,000 list, seed 0). Options and wordings: the 3,000 list's.
The options are read with the cache: the prompt once per deletion, then each option's tokens; checked at the start
against a plain forward of prompt + option.

    python difference_readout.py --shard 0/3 --out <file.pt> --gpu 0"""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import argparse
import json
import os
import random

KS = [1, 2, 5, 10, 20, 50, 100, 200]
RUNS = {8: 'runs/subspace_even_llama-8b_20261119_01', 10: 'runs/subspace_even_llama-8b_20261119_01', 12: 'runs/subspace_even_llama-8b_20261119_01',
        9: 'runs/subspace_even_llama-8b_20261120_01', 11: 'runs/subspace_even_llama-8b_20261120_01', 13: 'runs/subspace_even_llama-8b_20261120_01'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='llama-8b')
    parser.add_argument('--names-file', default='configs/pantheon_unique_names.json')
    parser.add_argument('--list', default='runs/subspace_even_llama-8b_20261119_01/list.json')
    parser.add_argument('--layers', type=int, nargs='+', default=[8, 12])
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--pin', type=float, default=1e-3)
    parser.add_argument('--chunk', type=int, default=147)
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--runs', default='')                 # 2026-11-20: one subspace run for every layer (other models)
    parser.add_argument('--out', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    runs = {d: args.runs for d in args.layers} if args.runs else RUNS
    assert single_gpu_visible()
    import torch
    from sca import lm
    tok, model = lm.load(args.model, 'float32')
    dev = model.device
    L = list(args.layers)
    names_all = [q['name'] for q in json.load(open(args.names_file))]
    start = len(tok(lm.start(tok), add_special_tokens=False)['input_ids'])
    alone_ids = lambda n: tok(lm.start(tok) + ' ' + n, add_special_tokens=False)['input_ids']

    S = {d: [] for d in L}
    early_sum = {d: torch.zeros(model.config.hidden_size, dtype=torch.float64, device=dev) for d in L}
    early_n = 0
    with torch.no_grad():
        for i in range(0, len(names_all), 256):
            ids = [alone_ids(n) for n in names_all[i: i + 256]]
            width = max(len(x) for x in ids)
            hs = model.model(torch.tensor([x + [0] * (width - len(x)) for x in ids], device=dev), output_hidden_states=True).hidden_states
            last = torch.tensor([len(x) - 1 for x in ids], device=dev)
            rr = torch.tensor([r for r, x in enumerate(ids) for _ in range(start, len(x) - 1)], device=dev, dtype=torch.long)
            cc = torch.tensor([c for x in ids for c in range(start, len(x) - 1)], device=dev, dtype=torch.long)
            early_n += len(rr)
            for d in L:
                S[d].append(hs[d][torch.arange(len(ids), device=dev), last].float())
                if len(rr):
                    early_sum[d] += hs[d][rr, cc].double().sum(0)
            del hs
    li = json.load(open(args.list))
    attrs = list(li['attrs'])
    Q, MU, D, R, V, dims = {}, {}, {}, {}, {}, {}
    for d in L:
        X = torch.cat(S[d])
        ev, vec = torch.linalg.eigh(torch.cov(X.double().T))
        pin = ev.clamp(min=0) < args.pin * ev.max()
        Q[d] = vec[:, ~pin].float()
        V[d] = vec.flip(1)[:, :max(KS)].float()
        MU[d] = dict(last=X.mean(0), early=(early_sum[d] / max(early_n, 1)).float())
        dims[d] = [int(pin.sum()), int((~pin).sum())]
        S[d] = None
        D[d] = {a: torch.linalg.qr(torch.load(f'{runs[d]}/{a}.pt', weights_only=False)['dirs'][d].double())[0].float().to(dev) for a in attrs}
        gen = torch.Generator(device='cpu').manual_seed(d)
        R[d] = Q[d] @ torch.linalg.qr(torch.randn(Q[d].shape[1], max(KS), generator=gen, dtype=torch.float64))[0].float().to(dev)
    print('base / identifying directions per layer', dims, flush=True)

    rows = [('none', None, 0)]
    for d in L:
        rows += [(kind, d, k) for kind in attrs + ['random', 'variance'] for k in KS] + [('identifying', d, dims[d][1])]

    def mat(kind, d, k):
        if kind == 'identifying':
            return Q[d]
        if kind == 'random':
            return R[d][:, :k]
        if kind == 'variance':
            return V[d][:, :k]
        return D[d][kind][:, :k]
    M_of = {r: mat(kind, d, k) for r, (kind, d, k) in enumerate(rows) if d is not None}
    state = {}

    def hook(d):
        mine = [(r, M_of[r]) for r, (kind, dd, k) in enumerate(rows) if dd == d]

        def f(module, inputs, output):
            pos = state.get('pos')
            if pos is None:
                return output
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[1] <= pos[-1]:                                          # an option's tokens after the cached prompt
                return output
            h = h.clone()
            r0 = state['r0']
            for r, M in mine:
                j = r - r0
                if not 0 <= j < h.shape[0]:
                    continue
                for ps, mu in ((pos[:-1], MU[d]['early']), (pos[-1:], MU[d]['last'])):
                    if not ps:
                        continue
                    x = h[j, ps].float()
                    h[j, ps] = (x - ((x - mu) @ M) @ M.T).to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return f
    for d in L:
        model.model.layers[d - 1].register_forward_hook(hook(d))

    def option_logps(ids, opts, nr, pos, r0):
        """log P(each option | prompt) for nr copies of the prompt, rows r0.. of the deletions; the deletion acts only on
        the prompt's forward (the name's states), the options are read from the cache. nr x options."""
        x = torch.tensor([ids] * nr, device=dev)
        state['pos'], state['r0'] = pos, r0
        out = model.model(x, use_cache=True)
        state['pos'] = None
        cache = out.past_key_values
        first = model.lm_head(out.last_hidden_state[:, -1]).log_softmax(-1)          # nr x vocab
        res = torch.zeros(nr, len(opts), device=dev)
        for o, t in enumerate(opts):
            lp = first[:, t[0]].clone()
            if len(t) > 1:
                y = torch.tensor([t[:-1]] * nr, device=dev)
                o2 = model.model(y, past_key_values=cache, use_cache=True)
                lps = model.lm_head(o2.last_hidden_state).log_softmax(-1)            # nr x (m-1) x vocab
                lp = lp + lps[:, torch.arange(len(t) - 1, device=dev), torch.tensor(t[1:], device=dev)].sum(1)
                cache.crop(-(len(t) - 1))                                      # back to the prompt (this version takes a negative count)
            res[:, o] = lp
        return res

    opts = {a: [tok.encode(' ' + v, add_special_tokens=False) for v in li['attrs'][a]['values']] for a in attrs}
    prompt = lambda n, a: tok(lm.start(tok) + ' ' + n + f"\nQ: {li['attrs'][a]['wording']} {li['attrs'][a]['how']}\nA:", add_special_tokens=False)['input_ids']
    on_list = {p['name'] for p in li['people']}
    chosen = json.load(open(os.environ["PLAN"]))["new"]
    part, parts = map(int, args.shard.split('/'))
    people = chosen[part::parts]

    # check the cached reading against a plain forward, untouched and with one deletion
    with torch.no_grad():
        n, a = people[0], 'country'
        ids = prompt(n, a)
        pos = list(range(start, len(alone_ids(n))))
        r_del = rows.index(('country', L[0], 20))
        worst = 0.0
        for r in (0, r_del):
            got = option_logps(ids, opts[a], 1, pos, r)[0]
            for o, t in enumerate(opts[a][:6]):
                state['pos'], state['r0'] = pos, r                             # a plain forward of prompt + option, the same deletion
                full = model.model(torch.tensor([ids + t], device=dev), use_cache=False).last_hidden_state[0, len(ids) - 1: len(ids) - 1 + len(t)]
                state['pos'] = None
                ref = model.lm_head(full).log_softmax(-1)[torch.arange(len(t), device=dev), torch.tensor(t, device=dev)].sum()
                worst = max(worst, float((got[o] - ref).abs()))
        print('check: cached option log-probs against a plain forward, largest |difference|', round(worst, 6), flush=True)

    logp = {a: torch.full((len(people), len(rows), len(opts[a])), float('nan')) for a in attrs}
    save = lambda upto, ended: torch.save(dict(logp={a: v[:upto] for a, v in logp.items()}, names=people[:upto], attrs=attrs, values={a: li['attrs'][a]['values'] for a in attrs},
                                               rows=rows, layers=L, ks=KS, dims=dims, ended=ended), args.out)
    for i, n in enumerate(people):
        base = alone_ids(n)
        pos = list(range(start, len(base)))
        for a in attrs:
            ids = prompt(n, a)
            if ids[: len(base)] != base:
                continue
            got = []
            for r0 in range(0, len(rows), args.chunk):
                nr = min(args.chunk, len(rows) - r0)
                with torch.no_grad():
                    got.append(option_logps(ids, opts[a], nr, pos, r0).cpu())
            logp[a][i] = torch.cat(got)
        if (i + 1) % 5 == 0:
            save(i + 1, False)
            print(i + 1, 'names', n, flush=True)
    save(len(people), True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
