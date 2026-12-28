"""Split held-out reading scores by membership in the original fitting vocabulary.

Preserve the full candidate set and original predictions. Reconstruct SCA at frozen
selected widths from cached states; use cached RAVEL predictions and GFR tie credits.
This script never loads a language model or reselects k.
"""
import argparse
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from experiments.reading_data import Reading, MODELS, SEVEN, load, validate_aligned

def stratify(labels, credits, fit):
    recalls = defaultdict(list)
    for label, credit in zip(labels, credits):
        if label:
            recalls[label].append(credit)
    for group, classes in [('in', sorted(set(recalls) & fit)), ('out', sorted(set(recalls) - fit))]:
        yield group, len(classes), sum(len(recalls[c]) for c in classes), (100 * st.mean(st.mean(recalls[c]) for c in classes) if classes else None)

def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    import torch
    torch.set_num_threads(2)
    results = []
    summary = []
    for m in MODELS:
        reader = Reading(args.runs, m)
        industry = load(args.runs/'industry_7/read'/m/'probe.json')
        for a in SEVEN:
            fit = set(industry['fit'] if a == 'industry' else reader.meta['attrs'][a]['values'])
            for s in range(3):
                k = reader.w[m,a][0]
                H,C,y,v = reader.candidate(a,s,k)
                pred, expected = validate_aligned(reader,a,s,H,C,y,v,k)
                old = industry['pred'] if a == 'industry' else reader.data[a]['probe']
                probe = old[100*s:100*(s+1)]
                gfr = load(args.runs/'gfr_matched/read'/m/a/'draws.json')[s]
                assert gfr['labels'] == y and len(probe) == len(y) == 100
                gc = [0.] * len(y)
                assert gfr['valid_indices'] == [i for i,label in enumerate(y) if label]
                for i,c in zip(gfr['valid_indices'],gfr['credits']):
                    gc[i] = float(c)
                for method, credits in [('SCA',[int(t==q) for t,q in zip(y,pred)]),('RAVEL',[int(t==q) for t,q in zip(y,probe)]),('GFR',gc)]:
                    parts=list(stratify(y,credits,fit))
                    if method=='SCA': target=expected
                    elif method=='GFR': target=gfr['BA']
                    else: target=None
                    if target is not None:
                        assert abs(sum(c*b for _,c,_,b in parts if c)/sum(c for _,c,_,_ in parts)-target)<1e-7
                    for group,classes,n,ba in parts:
                        results.append(dict(model=m,attribute=a,method=method,seed=s,group=group,classes=classes,n=n,ba=ba,k_selected=k if method=='SCA' else ''))
            for method in ('SCA','RAVEL','GFR'):
                row=dict(model=m,attribute=a,method=method)
                for group in ('in','out'):
                    x=[r for r in results if (r['model'],r['attribute'],r['method'],r['group'])==(m,a,method,group) and r['classes']]
                    row[group+'_draws']=len(x);row[group+'_ba']=round(st.mean(r['ba'] for r in x),2) if x else None
                summary.append(row)
    assert len(results)==378 and len(summary)==63
    args.out.mkdir(parents=True,exist_ok=True)
    write(args.out/'reading_vocab_split_by_seed.csv',results)
    write(args.out/'reading_vocab_split.csv',summary)
    print('Verified 3 models × 7 attributes × 3 methods × 3 draws × 2 groups:',len(results),'rows')
if __name__=='__main__':
    main()
