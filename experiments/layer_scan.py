"""Step one's ablation on ALL names, one layer at a time, keeping the mean .

As layer_curve_delete.py with one change, the operation: at one layer d (each of 1..31 in turn), at every token of the
name, only the differences between people along M are removed and what every name shares is kept:
    x  ->  x - (x - mu) M M^T
mu = the mean over all names alone at layer d: at the name's last token the mean of last-token states, at its earlier
tokens the mean of earlier-token states (each position keeps what every name shares at such a position). M is the
identifying part Q, the base P, or as many random directions as Q has (seed d), all from the split of layer d (all names
alone, last token, variance below --pin of the largest -> base). The same rule for all three.
Prompt: the name first, then "\\nQ: <wording 1> <format>\\nA:", then the original answer (the model's own, all_answers.py,
cleaned). Saved per name, attribute and row: log-probability of the first 2 tokens, the first 3, and the whole answer.
Order: the 500 names drawn at random with seed 0 first (so the 100 used before come early), then the rest; --shard k/n.

    python layer_curve_mean.py --answers <all.json> --shard 0/4 --out <file.pt> --gpu 0"""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import argparse
import json
import os
import random
import re

clean = lambda s: re.split(r'\. |  ', s or '')[0].strip().rstrip('.').strip()
KINDS = ('identifying', 'base', 'random')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='llama-8b')
    parser.add_argument('--names-file', default='configs/pantheon_unique_names.json')
    parser.add_argument('--answers', required=True)
    parser.add_argument('--first', type=int, default=1)
    parser.add_argument('--last', type=int, default=31)
    parser.add_argument('--pin', type=float, default=1e-3)
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--count', type=int, default=0)       # 2026-11-20: first N of the order only (0 = all)
    parser.add_argument('--out', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(args.gpu))
    import torch
    from sca import lm
    tok, model = lm.load(args.model, 'float32')
    dev = model.device
    L = list(range(args.first, args.last + 1))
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
    B, MU, dims = {}, {}, {}
    for d in L:
        X = torch.cat(S[d])
        ev, vec = torch.linalg.eigh(torch.cov(X.double().T))
        pin = ev.clamp(min=0) < args.pin * ev.max()
        Q = vec[:, ~pin].float()
        gen = torch.Generator(device='cpu').manual_seed(d)
        R = torch.linalg.qr(torch.randn(Q.shape[0], Q.shape[1], generator=gen, dtype=torch.float64))[0].float().to(dev)
        B[d] = dict(identifying=Q, base=vec[:, pin].float(), random=R)
        MU[d] = dict(last=X.mean(0), early=(early_sum[d] / max(early_n, 1)).float())
        dims[d] = [int(pin.sum()), int((~pin).sum())]
        S[d] = None
    print('base / identifying directions per layer', dims, '; earlier tokens', early_n, flush=True)
    rows = [('none', None)] + [(k, d) for d in L for k in KINDS]
    state = {}

    def hook(d):
        mine = [(r, k) for r, (k, dd) in enumerate(rows) if dd == d]

        def f(module, inputs, output):
            pos = state.get('pos')
            if pos is None:
                return output
            h = output[0] if isinstance(output, tuple) else output
            h = h.clone()
            for r, k in mine:
                M = B[d][k]
                for ps, mu in ((pos[:-1], MU[d]['early']), (pos[-1:], MU[d]['last'])):
                    if not ps:
                        continue
                    x = h[r, ps].float()
                    h[r, ps] = (x - ((x - mu) @ M) @ M.T).to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return f
    for d in L:
        model.model.layers[d - 1].register_forward_hook(hook(d))
    A = json.load(open(args.answers))
    attrs = list(A['facts'])
    first500 = random.Random(0).sample(names_all, 500)
    s500 = set(first500)
    order = first500 + [n for n in names_all if n not in s500]
    if args.count:
        order = order[: args.count]
    part, parts = map(int, args.shard.split('/'))
    people = order[part::parts]
    out = torch.full((len(people), len(attrs), len(rows), 3), float('nan'))
    save = lambda upto, ended: torch.save(dict(logp=out[:upto], names=people[:upto], attrs=attrs, rows=rows, layers=L, dims=dims,
                                               readouts=['first2', 'first3', 'whole'], ended=ended), args.out)
    for i, n in enumerate(people):
        base = alone_ids(n)
        pos = list(range(start, len(base)))
        for a_i, a in enumerate(attrs):
            ans = clean(A['answers'][n][a][0])
            ids = tok(lm.start(tok) + ' ' + n + f"\nQ: {A['facts'][a]['wordings'][0]} {A['facts'][a]['how']}\nA:", add_special_tokens=False)['input_ids']
            if not ans or ids[: len(base)] != base:
                continue
            t = tok.encode(' ' + ans, add_special_tokens=False)
            x = torch.tensor([ids + t] * len(rows), device=dev)
            state['pos'] = pos
            with torch.no_grad():
                hid = model.model(x).last_hidden_state[:, len(ids) - 1: len(ids) - 1 + len(t)]
                lp = model.lm_head(hid).log_softmax(-1)[:, torch.arange(len(t), device=dev), torch.tensor(t, device=dev)]
            state['pos'] = None
            out[i, a_i, :, 0] = lp[:, :2].sum(1).cpu()
            out[i, a_i, :, 1] = lp[:, :3].sum(1).cpu()
            out[i, a_i, :, 2] = lp.sum(1).cpu()
        if (i + 1) % 25 == 0:
            save(i + 1, False)
            print(i + 1, 'names', n, flush=True)
    save(len(people), True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
