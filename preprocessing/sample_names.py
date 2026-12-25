"""Names spread as evenly as possible in the identifying space . No label of any kind is used.

Space: every Pantheon name alone after the start, last token, the state after layer l; base / identifying directions
from all the names (variance below --pin of the largest -> base, as in step one); a name's point is the identifying
part of its state.
Thinning (a greedy maximin design): repeatedly take the two remaining names nearest to each other (plain distance)
and drop the one whose next-nearest remaining name is nearer, until none is left; the order of dropping ranks the
names, and the last n form an even set for every n (the sets are nested).
Done for each layer of --layers; reported: how many of the last --n names the layers share, against what random sets
of that size would share.
Output --out (JSON: per layer the names in the order they are dropped, the last one last).

    python run.py sample-names --out <file> --gpu 0 [--layers 8 12 16] [--n 3000]"""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='llama-8b')
    parser.add_argument('--names-file', default='configs/pantheon_unique_names.json')
    parser.add_argument('--layers', type=int, nargs='*', default=[8, 12, 16])
    parser.add_argument('--n', type=int, default=3000)
    parser.add_argument('--pin', type=float, default=1e-3)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(args.gpu))
    import torch
    from common import lm
    tok, model = lm.load(args.model, 'float32')
    dev = model.device
    names = [q['name'] for q in json.loads(Path(args.names_file).read_text())]
    L = list(args.layers)
    out = {d: [] for d in L}
    with torch.no_grad():
        for i in range(0, len(names), 256):
            ids = [tok(lm.start(tok) + ' ' + n, add_special_tokens=False)['input_ids'] for n in names[i: i + 256]]
            width = max(len(x) for x in ids)
            hs = model.model(torch.tensor([x + [0] * (width - len(x)) for x in ids], device=dev), output_hidden_states=True).hidden_states
            last = torch.tensor([len(x) - 1 for x in ids], device=dev)
            for d in L:
                out[d].append(hs[d][torch.arange(len(ids), device=dev), last].float())
    del model
    torch.cuda.empty_cache()
    order, dims = {}, {}
    N = len(names)
    for d in L:
        S = torch.cat(out[d])
        ev, vec = torch.linalg.eigh(torch.cov(S.double().T))
        P = vec[:, ev.clamp(min=0) < args.pin * ev.max()].float()
        dims[d] = [int(P.shape[1]), int(vec.shape[1] - P.shape[1])]
        X = S - (S @ P) @ P.T
        D = torch.cdist(X, X)
        D.fill_diagonal_(float('inf'))
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        nn_d, nn_i = D.min(1)
        dropped = []
        for _ in range(N - 1):
            i = int(torch.where(alive, nn_d, torch.full_like(nn_d, float('inf'))).argmin())
            j = int(nn_i[i])
            def second(k, other):
                row = D[k].clone()
                row[~alive] = float('inf')
                row[other] = float('inf')
                return float(row.min())
            r = i if second(i, j) < second(j, i) else j
            alive[r] = False
            D[:, r] = float('inf')
            dropped.append(r)
            hit = alive & (nn_i == r)
            if hit.any():
                nn_d[hit], nn_i[hit] = D[hit].min(1)
            nn_d[r] = float('inf')
        dropped.append(int(alive.nonzero()[0]))
        order[d] = [names[k] for k in dropped]
        print('layer', d, 'identifying directions', dims[d][1], 'done', flush=True)
        del D, X, S
        torch.cuda.empty_cache()
    keep = {d: set(order[d][-args.n:]) for d in L}
    expect = args.n * args.n / N
    for a in L:
        for b in L:
            if a < b:
                print(f'layers {a} and {b}: {len(keep[a] & keep[b])} of {args.n} shared (random sets would share about {expect:.0f})')
    every = set.intersection(*keep.values())
    print('shared by all layers', len(every))
    args.out.write_text(json.dumps(dict(tool='even_names.py', model=args.model, layers=L, dims={str(d): v for d, v in dims.items()}, n=args.n,
                                        order={str(d): v for d, v in order.items()}), ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
