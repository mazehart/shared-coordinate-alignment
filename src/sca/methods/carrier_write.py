"""Which attributes does putting in one value bring along? Every value of every attribute, one at a time, put into the
average person : the edit counterpart of the deletion table.

As edit_concept.py with one value at a time over all seven attributes, at one setting: layer 8 (every attribute is still
to be read there; domain is read first, at 8-11) and k = 20 directions (where the one-attribute edit reached its
plateau, 0.93). In the state after layer 8: every token of the name, the identifying part set to what every name shares
(the average person); the name's last token, + c_a(v) = s_a ((h(v) - mean over a's values of h) V_a) V_a^T (h(v): the
value put in alone, last token; V_a: a's first 20 directions; s_a: the people's differences over the values', on V_a).
Birth years written as decades ("189" -> "1890s"; they do not go in, kept as a stated shortfall). Carriers: the 100
names of the deletions (not on the 3,000 list, seed 0). Rows: untouched; average person; each value of each attribute.
Read: every attribute's option log-probabilities (cached prompt, then each option).

    python edit_relations.py --shard 0/3 --out <file.pt> --gpu 1"""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import argparse
import json
import os
import random

R1 = 'runs/subspace_even_llama-8b_20261119_01'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='llama-8b')
    parser.add_argument('--runs', default=R1)                 # 2026-11-20: the subspace run (other models)
    parser.add_argument('--names-file', default='configs/pantheon_unique_names.json')
    parser.add_argument('--list', default='runs/subspace_even_llama-8b_20261119_01/list.json')
    parser.add_argument('--layer', type=int, default=8)
    parser.add_argument('--k', type=int, default=20)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--pin', type=float, default=1e-3)
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--out', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    assert single_gpu_visible()
    import torch
    from sca import lm
    tok, model = lm.load(args.model, 'float32')
    dev = model.device
    d, K = args.layer, args.k
    names_all = [q['name'] for q in json.load(open(args.names_file))]
    start = len(tok(lm.start(tok), add_special_tokens=False)['input_ids'])
    alone_ids = lambda n: tok(lm.start(tok) + ' ' + n, add_special_tokens=False)['input_ids']

    @torch.no_grad()
    def last_and_early(texts):
        lasts, esum, en = [], torch.zeros(model.config.hidden_size, dtype=torch.float64, device=dev), 0
        for i in range(0, len(texts), 256):
            ids = [alone_ids(n) for n in texts[i: i + 256]]
            width = max(len(x) for x in ids)
            h = model.model(torch.tensor([x + [0] * (width - len(x)) for x in ids], device=dev), output_hidden_states=True).hidden_states[d]
            lasts.append(h[torch.arange(len(ids), device=dev), torch.tensor([len(x) - 1 for x in ids], device=dev)].double())
            rr = torch.tensor([r for r, x in enumerate(ids) for _ in range(start, len(x) - 1)], device=dev, dtype=torch.long)
            cc = torch.tensor([c for x in ids for c in range(start, len(x) - 1)], device=dev, dtype=torch.long)
            if len(rr):
                esum += h[rr, cc].double().sum(0)
                en += len(rr)
        return torch.cat(lasts), esum / max(en, 1)
    X, early = last_and_early(names_all)
    ev, vec = torch.linalg.eigh(torch.cov(X.T))
    pin = ev.clamp(min=0) < args.pin * ev.max()
    Q = vec[:, ~pin].float()
    mu_last, mu_early = X.mean(0).float(), early.float()
    li = json.load(open(args.list))
    attrs = list(li['attrs'])
    vals = {a: li['attrs'][a]['values'] for a in attrs}
    C = {}
    for a in attrs:
        kp = torch.load(f'{args.runs}/{a}.pt', weights_only=False)
        V = kp['dirs'][d][:, :K].double().to(dev)
        Pp = kp['place'][d][:, :K].double().to(dev)
        Pp = Pp - Pp.mean(0)
        h, _ = last_and_early([v + '0s' if a == 'year' else v for v in vals[a]])
        cv = (h - h.mean(0)) @ V
        s = Pp.pow(2).sum(1).mean().sqrt() / cv.pow(2).sum(1).mean().sqrt()
        C[a] = (s * cv @ V.T).float()
        print(a, 'scale', round(float(s), 3), flush=True)
    rows = [('none', None, None), ('average', None, None)] + [('edit', a, v) for a in attrs for v in range(len(vals[a]))]
    add = torch.stack([torch.zeros(model.config.hidden_size, device=dev)] * 2 + [C[a][v] for _, a, v in rows[2:]])
    state = {}

    def hook(module, inputs, output):
        pos = state.get('pos')
        if pos is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        h = h.clone()
        for ps, mu in ((pos[:-1], mu_early), (pos[-1:], mu_last)):
            if not ps:
                continue
            x = h[1:, ps].float()                                              # every row but the untouched one
            h[1:, ps] = (x - ((x - mu) @ Q) @ Q.T).to(h.dtype)
        h[:, pos[-1]] = (h[:, pos[-1]].float() + add).to(h.dtype)               # rows 0 and 1 add zero
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
    model.model.layers[d - 1].register_forward_hook(hook)

    def option_logps(ids, opts, pos):
        state['pos'] = pos
        out = model.model(torch.tensor([ids] * len(rows), device=dev), use_cache=True)
        state['pos'] = None
        cache = out.past_key_values
        first = model.lm_head(out.last_hidden_state[:, -1]).log_softmax(-1)
        res = torch.zeros(len(rows), len(opts), device=dev)
        for o, t in enumerate(opts):
            lp = first[:, t[0]].clone()
            if len(t) > 1:
                o2 = model.model(torch.tensor([t[:-1]] * len(rows), device=dev), past_key_values=cache, use_cache=True)
                lps = model.lm_head(o2.last_hidden_state).log_softmax(-1)
                lp = lp + lps[:, torch.arange(len(t) - 1, device=dev), torch.tensor(t[1:], device=dev)].sum(1)
                cache.crop(-(len(t) - 1))
            res[:, o] = lp
        return res.cpu()

    opts = {a: [tok.encode(' ' + v, add_special_tokens=False) for v in vals[a]] for a in attrs}
    prompt = lambda n, a: tok(lm.start(tok) + ' ' + n + f"\nQ: {li['attrs'][a]['wording']} {li['attrs'][a]['how']}\nA:", add_special_tokens=False)['input_ids']
    on_list = {p['name'] for p in li['people']}
    chosen = json.load(open(os.environ["PLAN"]))["new"]
    part, parts = map(int, args.shard.split('/'))
    people = chosen[part::parts]
    logp = {a: torch.full((len(people), len(rows), len(opts[a])), float('nan')) for a in attrs}
    save = lambda upto, ended: torch.save(dict(logp={a: v[:upto] for a, v in logp.items()}, names=people[:upto], attrs=attrs, values=vals,
                                               rows=rows, layer=d, k=K, ended=ended), args.out)
    for i, n in enumerate(people):
        base = alone_ids(n)
        pos = list(range(start, len(base)))
        for a in attrs:
            ids = prompt(n, a)
            if ids[: len(base)] != base:
                continue
            with torch.no_grad():
                logp[a][i] = option_logps(ids, opts[a], pos)
        if (i + 1) % 10 == 0:
            save(i + 1, False)
            print(i + 1, 'names', n, flush=True)
    save(len(people), True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
