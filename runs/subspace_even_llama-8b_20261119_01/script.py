"""The subspace of one attribute inside the identifying part, on the list of names spread evenly in the identifying
space (even_list.py: 3,000 names, layer 16, no label used to choose them; 2026-11-19, the user: "用这3000人…根据大模型的
那个回答，你直接开始做…属性的划分空间吧"). This is attribute_list.py with two changes: the base / identifying split is
computed from ALL the names (the user: the first step tells people apart, the second finds the attributes inside it),
and every person's gradients are saved at --save layers (identifying coordinates, half precision) so that any later
choice of people is done on saved data without running the model again.
Nothing in the model is changed; no answer is used to find the subspace.

Base / identifying directions P_l / Q_l: all the names, alone, last token, variance below --pin of the largest -> base
(as in step one).
Form: the name first, exactly as when put in alone, then "\\nQ: <wording 1> <format>\\nA:".
Per person (everyone on the list) and layer l: for every value v of the attribute, the gradient of
log P(the whole of ' v' written after the prompt) with respect to the state of the name's last token after layer l; the
mean over the values is taken out; the identifying part is kept; the person's rows are scaled to unit total length.
M_l = the sum over the people of G^T G; its eigen-directions in order of energy are the attribute's directions.
Read per layer:
    energy   the share of all the gradient energy in the first k directions (random: k / K)
    halves   the same subspace from either half of the list? mean squared cosine between the first k directions of the
             two halves (1 = the same)
    apart    for the people whose answer is one of the values: the mean position of their own value's other people is
             nearer than that of every other value; distance by the gradient metric of M (every direction weighted by
             its energy); 'whole': plain distance in the identifying part; chance: a guess in proportion to the sizes
Saved: summary (JSON) and, for pictures, the first 200 directions per layer with their energies and every person's
place on the first 50 (.pt, small).

    python attribute_list.py --list <list.json> --attr country --out <prefix> --gpu 0"""
import argparse
import json
import os

KS = [1, 2, 5, 10, 20, 50, 100, 200]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='llama-8b')
    parser.add_argument('--list', required=True)
    parser.add_argument('--attr', required=True)
    parser.add_argument('--layers', type=int, nargs='*', default=[4, 6, 8, 10, 12, 16, 20, 24, 28])
    parser.add_argument('--chunk', type=int, default=48)
    parser.add_argument('--save', type=int, nargs='*', default=[8, 12, 16, 24])
    parser.add_argument('--pin', type=float, default=1e-3)
    parser.add_argument('--out', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    import torch
    from sca import lm
    tok, model = lm.load(args.model, 'float32')
    dev = model.device
    L = list(args.layers)
    li = json.load(open(args.list))
    A = li['attrs'][args.attr]
    values = A['values']
    alone_ids = lambda n: tok(lm.start(tok) + ' ' + n, add_special_tokens=False)['input_ids']
    prompt = lambda n: tok(lm.start(tok) + ' ' + n + f"\nQ: {A['wording']} {A['how']}\nA:", add_special_tokens=False)['input_ids']
    people = [p for p in li['people'] if prompt(p['name'])[: len(alone_ids(p['name']))] == alone_ids(p['name'])]
    print(args.attr, len(values), 'values;', len(people), 'of', len(li['people']), 'people kept (the name is a prefix of the prompt)', flush=True)

    @torch.no_grad()
    def alone(names):
        out = {d: [] for d in L}
        for i in range(0, len(names), 256):
            ids = [alone_ids(n) for n in names[i: i + 256]]
            width = max(len(x) for x in ids)
            hs = model.model(torch.tensor([x + [0] * (width - len(x)) for x in ids], device=dev), output_hidden_states=True).hidden_states
            last = torch.tensor([len(x) - 1 for x in ids], device=dev)
            for d in L:
                out[d].append(hs[d][torch.arange(len(ids), device=dev), last].float())
        return {d: torch.cat(v) for d, v in out.items()}
    S = alone(li['direction_names'])
    P, Qb, dims = {}, {}, {}
    for d in L:
        ev, vec = torch.linalg.eigh(torch.cov(S[d].double().T))
        pin = ev.clamp(min=0) < args.pin * ev.max()
        P[d], Qb[d] = vec[:, pin].float(), vec[:, ~pin].float()
        dims[d] = [int(P[d].shape[1]), int(vec.shape[1] - P[d].shape[1])]
    del S
    print('direction names', len(li['direction_names']), 'base/identifying directions per layer', dims, flush=True)
    Hs = alone([p['name'] for p in people])
    H = {d: Hs[d] - (Hs[d] @ P[d]) @ P[d].T for d in L}
    del Hs
    value_ids = [tok.encode(' ' + v, add_special_tokens=False) for v in values]
    W = model.config.hidden_size
    M = torch.zeros(2, len(L), W, W, device=dev)                                # one accumulator per half
    saved = {l: [] for l in args.save}
    for i, p in enumerate(people):
        ids, pos = prompt(p['name']), len(alone_ids(p['name'])) - 1
        got = [[] for _ in L]
        for c0 in range(0, len(values), args.chunk):
            vs = value_ids[c0: c0 + args.chunk]
            rows = [ids + t for t in vs]
            width = max(len(r) for r in rows)
            x = torch.tensor([r + [0] * (width - len(r)) for r in rows], device=dev)
            emb = model.model.embed_tokens(x).detach().requires_grad_(True)
            out = model.model(inputs_embeds=emb, output_hidden_states=True)
            rr = torch.tensor([r for r, t in enumerate(vs) for _ in t], device=dev)
            at = torch.tensor([len(ids) - 1 + k for t in vs for k in range(len(t))], device=dev)
            tg = torch.tensor([k for t in vs for k in t], device=dev)
            lp = model.lm_head(out.last_hidden_state[rr, at]).log_softmax(-1)[torch.arange(len(tg), device=dev), tg]
            grads = torch.autograd.grad(lp.sum(), [out.hidden_states[l] for l in L])
            for j in range(len(L)):
                got[j].append(grads[j][:, pos].float())
            del out, lp, grads, emb
        with torch.no_grad():
            for j, l in enumerate(L):
                g = torch.cat(got[j])
                g = g - g.mean(0)
                gi = g - (g @ P[l]) @ P[l].T
                gi = gi / gi.norm()
                M[p['half'], j] += gi.T @ gi
                if l in saved:
                    saved[l].append((gi @ Qb[l]).half().cpu())               # values x identifying directions
        if i % 100 == 0:
            print(i, p['name'], p['answers'][args.attr], flush=True)
    has = torch.tensor([p['answers'][args.attr] in values for p in people], device=dev)
    y = torch.tensor([values.index(p['answers'][args.attr]) if p['answers'][args.attr] in values else -1 for p in people], device=dev)
    nv = len(values)
    size = torch.bincount(y[has], minlength=nv).float()
    chance = float(((size - 1) / (size.sum() - 1) * size / size.sum()).sum())
    summary = dict(tool='attribute_even.py', attr=args.attr, model=args.model, values=values, people=len(people), with_value=int(has.sum()),
                   layers=L, dims={str(d): v for d, v in dims.items()}, chance=chance, ks=KS, rows=[])
    keep = dict(layers=L, values=values, names=[p['name'] for p in people], y=y.cpu(), dirs={}, energy={}, place={})

    def apart(X):
        Xv, yv = X[has], y[has]
        Sum = torch.zeros(nv, X.shape[1], device=dev).index_add_(0, yv, Xv)
        D = torch.cdist(Xv, Sum / size[:, None]) ** 2
        own = (Sum[yv] - Xv) / (size[yv] - 1)[:, None]                         # own value without the person
        D[torch.arange(len(yv), device=dev), yv] = ((Xv - own) ** 2).sum(1)
        return float((D.argmin(1) == yv).float().mean())
    with torch.no_grad():
        for j, l in enumerate(L):
            ev, V = torch.linalg.eigh((M[0, j] + M[1, j]).double())
            ev, V = ev.flip(0).clamp(min=0), V.flip(1)
            e0, V0 = torch.linalg.eigh(M[0, j].double())
            e1, V1 = torch.linalg.eigh(M[1, j].double())
            V0, V1 = V0.flip(1), V1.flip(1)
            energy = {k: float(ev[:k].sum() / ev.sum()) for k in KS}
            halves = {k: float((V0[:, :k].T @ V1[:, :k]).pow(2).sum() / k) for k in KS}
            ap, aw = apart(H[l] @ (V * ev.sqrt()).float()), apart(H[l])
            keep['dirs'][l], keep['energy'][l] = V[:, :200].half().cpu(), (ev[:200] / ev.sum()).float().cpu()
            keep['place'][l] = (H[l] @ V[:, :50].float()).half().cpu()
            summary['rows'].append(dict(layer=l, K=dims[l][1], energy=energy, halves=halves, apart=ap, apart_whole=aw))
            print(f'layer {l}: energy k=5 {energy[5]:.2f} k=50 {energy[50]:.2f}; halves k=5 {halves[5]:.2f} k=50 {halves[50]:.2f}; apart {ap:.2f} (whole {aw:.2f}; chance {chance:.3f})', flush=True)
    json.dump(summary, open(args.out + '.json', 'w'), ensure_ascii=False)
    torch.save(keep, args.out + '.pt')
    torch.save(dict(names=[p['name'] for p in people], values=values, layers=args.save, Q={l: Qb[l].half().cpu() for l in args.save},
                    H={l: (H[l] @ Qb[l]).half().cpu() for l in args.save}, G={l: torch.stack(saved[l]) for l in args.save}), args.out + '_grads.pt')


if __name__ == '__main__':
    main()
