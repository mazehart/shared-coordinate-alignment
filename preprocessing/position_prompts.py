"""Does the model use the same identifying part when the name stands at different places in the question? Step one's
per-layer ablation, the mean kept, under three wordings of each question that put the name first, in the middle, and at
the end .

As experiments/layer_scan.py (split of each layer 1..31 from all names alone, random directions seed = layer, the same 100
names drawn with seed 0, x -> x - (x - mu) M M^T at every token of the name). One change: the wording, three per
attribute (WORDINGS; 'first' is the question used so far). With the name inside the question, the words before it reach
the name's states, so these differ between wordings; the directions stay those of names alone. mu = what every name
shares in THIS wording at such a position: the mean over all names put in the same wording (the text up to the name),
at the name's last token and at its earlier tokens. The original answer = the model's own greedy reply to that wording
(cut at the first line break, ". " or double space). Read: log-probability of the first 2 tokens, the first 3, and the
whole original answer, untouched and after each change. Also saved: the replies and whether each agrees with the reply
to the question used so far (collect_answers.py).

    python run.py position-prompts --answers <all.json> --attrs gender year --out <file.pt> --gpu 0"""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import argparse
import json
import os
import random
import re

clean = lambda s: re.split(r'\. |  ', (s or '').split('\n')[0])[0].strip().rstrip('.').strip()
KINDS = ('identifying', 'base', 'random')
DOMAINS = 'Arts, Business & Law, Exploration, Humanities, Institutions, Public Figure, Science & Technology, Sports'
WORDINGS = dict(
    gender=dict(first="{n}\nQ: What is this person's gender? Answer with one word.\nA:",
                middle='Q: Is {n} male or female? Answer with one word.\nA:',
                end='Q: What is the gender of {n}? Answer with one word.\nA:'),
    year=dict(first='{n}\nQ: In which year was this person born? Answer with the year only.\nA:',
              middle='Q: In which year was {n} born? Answer with the year only.\nA:',
              end='Q: What is the birth year of {n}? Answer with the year only.\nA:'),
    country=dict(first='{n}\nQ: Which country was this person born in? Answer with the country only.\nA:',
                 middle='Q: In which country was {n} born? Answer with the country only.\nA:',
                 end='Q: What is the country of birth of {n}? Answer with the country only.\nA:'),
    city=dict(first='{n}\nQ: In which city was this person born? Answer with the city only.\nA:',
              middle='Q: In which city was {n} born? Answer with the city only.\nA:',
              end='Q: What is the city of birth of {n}? Answer with the city only.\nA:'),
    continent=dict(first='{n}\nQ: On which continent was this person born? Answer with the continent only.\nA:',
                   middle='Q: On which continent was {n} born? Answer with the continent only.\nA:',
                   end='Q: What is the continent of birth of {n}? Answer with the continent only.\nA:'),
    occupation=dict(first="{n}\nQ: What is this person's occupation? Answer with the occupation only.\nA:",
                    middle='Q: What did {n} do for a living? Answer with the occupation only.\nA:',
                    end='Q: What is the occupation of {n}? Answer with the occupation only.\nA:'),
    domain=dict(first='{n}\nQ: Which of these domains does this person belong to: ' + DOMAINS + '? Answer with the domain only.\nA:',
                middle='Q: Which of these domains does {n} belong to: ' + DOMAINS + '? Answer with the domain only.\nA:',
                end='Q: ' + DOMAINS + ': which of these is the domain of {n}? Answer with the domain only.\nA:'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='llama-8b')
    parser.add_argument('--names-file', default='configs/pantheon_unique_names.json')
    parser.add_argument('--answers', required=True)
    parser.add_argument('--attrs', nargs='+', required=True)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--pin', type=float, default=1e-3)
    parser.add_argument('--out', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(args.gpu))
    import torch
    from common import lm
    tok, model = lm.load(args.model, 'float32')
    dev = model.device
    W = model.config.hidden_size
    L = list(range(1, model.config.num_hidden_layers))
    names_all = [q['name'] for q in json.load(open(args.names_file))]
    bos = lm.start(tok)
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids']

    def pieces(tmpl, n):
        before = tmpl.split('{n}')[0]
        return enc(bos + ' ' + before + n), enc((bos + ' ' + before).rstrip())

    def run_states(ids_list, spans, f):
        for i in range(0, len(ids_list), 128):
            ids = ids_list[i: i + 128]
            width = max(len(x) for x in ids)
            with torch.no_grad():
                hs = model.model(torch.tensor([x + [0] * (width - len(x)) for x in ids], device=dev), output_hidden_states=True).hidden_states
            f(hs, spans[i: i + 128])
            del hs

    def name_means(tmpl, keep=False):
        ids_c, sp_c = [], []
        for n in names_all:
            upto, head = pieces(tmpl, n)
            if upto[: len(head)] == head and len(upto) > len(head):
                ids_c.append(upto)
                sp_c.append((len(head), len(upto)))
        sums = {k: {d: torch.zeros(W, dtype=torch.float64, device=dev) for d in L} for k in ('last', 'early')}
        cnt = dict(last=0, early=0)
        lasts = {d: [] for d in L}

        def add(hs, sp):
            rl = torch.arange(len(sp), device=dev)
            cl = torch.tensor([b - 1 for _, b in sp], device=dev)
            re_ = torch.tensor([j for j, (a, b) in enumerate(sp) for _ in range(a, b - 1)], device=dev, dtype=torch.long)
            ce = torch.tensor([p for a, b in sp for p in range(a, b - 1)], device=dev, dtype=torch.long)
            cnt['last'] += len(sp)
            cnt['early'] += len(re_)
            for d in L:
                x = hs[d][rl, cl]
                sums['last'][d] += x.double().sum(0)
                if keep:
                    lasts[d].append(x.float())
                if len(re_):
                    sums['early'][d] += hs[d][re_, ce].double().sum(0)
        run_states(ids_c, sp_c, add)
        mu = {k: {d: (sums[k][d] / max(cnt[k], 1)).float() for d in L} for k in ('last', 'early')}
        return mu, lasts, cnt

    # the split, from all names alone (the 'first' wording's text up to the name is the name alone)
    mu_alone, lasts, _ = name_means('{n}', keep=True)
    B, dims = {}, {}
    for d in L:
        X = torch.cat(lasts[d])
        ev, vec = torch.linalg.eigh(torch.cov(X.double().T))
        pin = ev.clamp(min=0) < args.pin * ev.max()
        Q = vec[:, ~pin].float()
        gen = torch.Generator(device='cpu').manual_seed(d)
        R = torch.linalg.qr(torch.randn(Q.shape[0], Q.shape[1], generator=gen, dtype=torch.float64))[0].float().to(dev)
        B[d] = dict(identifying=Q, base=vec[:, pin].float(), random=R)
        dims[d] = [int(pin.sum()), int((~pin).sum())]
        lasts[d] = None
    print('split from names alone; base / identifying per layer', dims, flush=True)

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
            mu = state['mu']
            for r, k in mine:
                M = B[d][k]
                for ps, m in ((pos[:-1], mu['early'][d]), (pos[-1:], mu['last'][d])):
                    if not ps:
                        continue
                    x = h[r, ps].float()
                    h[r, ps] = (x - ((x - m) @ M) @ M.T).to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return f
    for d in L:
        model.model.layers[d - 1].register_forward_hook(hook(d))

    A = json.load(open(args.answers))
    people = random.Random(0).sample(names_all, args.count)
    result = {}
    for a in args.attrs:
        for wk, tmpl in WORDINGS[a].items():
            mu, _, cnt = (mu_alone, None, None) if wk == 'first' else name_means(tmpl)
            state['mu'] = mu
            out = torch.full((len(people), len(rows), 3), float('nan'))
            replies, agree = {}, []
            for i, n in enumerate(people):
                upto, head = pieces(tmpl, n)
                ids = enc(bos + ' ' + tmpl.format(n=n))
                if upto[: len(head)] != head or ids[: len(upto)] != upto:
                    continue
                pos = list(range(len(head), len(upto)))
                with torch.no_grad():
                    g = model.generate(torch.tensor([ids], device=dev), max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
                ans = clean(tok.decode(g[0, len(ids):], skip_special_tokens=True))
                replies[n] = ans
                agree.append(ans.lower() == clean(A['answers'][n][a][0]).lower())
                if not ans:
                    continue
                t = enc(' ' + ans)
                x = torch.tensor([ids + t] * len(rows), device=dev)
                state['pos'] = pos
                with torch.no_grad():
                    hid = model.model(x).last_hidden_state[:, len(ids) - 1: len(ids) - 1 + len(t)]
                    lp = model.lm_head(hid).log_softmax(-1)[:, torch.arange(len(t), device=dev), torch.tensor(t, device=dev)]
                state['pos'] = None
                out[i, :, 0] = lp[:, :2].sum(1).cpu()
                out[i, :, 1] = lp[:, :3].sum(1).cpu()
                out[i, :, 2] = lp.sum(1).cpu()
            result[f'{a}|{wk}'] = dict(logp=out, replies=replies, agree_with_default=sum(agree) / max(len(agree), 1), template=tmpl)
            torch.save(dict(people=people, rows=rows, layers=L, dims=dims, readouts=['first2', 'first3', 'whole'], results=result), args.out)
            print(a, wk, 'done; replies agreeing with the question used so far', round(result[f'{a}|{wk}']['agree_with_default'], 3), flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
