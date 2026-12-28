"""Check balanced reading accuracy at each attribute's selected dimension.

Project cached states onto the selected directions on CPU. For each draw,
keep name coordinates fixed and compare aligned scores with those from
100 permutations and 100 rotations of the concept coordinates. With
--check, validate only the aligned scores.
"""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import argparse,csv,statistics as st
from pathlib import Path
import numpy as np
import torch
from experiments.reading_data import Reading,MODELS,SEVEN,ba,proper_rotation,validate_aligned,HERE

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,default=HERE.parents[1]);p.add_argument('--out',type=Path,default=HERE/'reading_selected.csv');p.add_argument('--check',action='store_true');p.add_argument('--model',choices=MODELS);args=p.parse_args()
    torch.set_num_threads(2); rows=[]
    for m in (args.model,) if args.model else MODELS:
        R=Reading(args.runs,m)
        for a in SEVEN:
            k=R.w[m,a][0]
            for s in range(3):
                H,C,y,v=R.candidate(a,s,k);_,aligned=validate_aligned(R,a,s,H,C,y,v,k)
                if args.check: continue
                rng=np.random.default_rng(s); perm=[]; rot=[]; vv=np.array(v)
                for i in range(100):
                    perm.append(ba(y,vv[(H@C[:,rng.permutation(k)].T).argmax(1)].tolist()))
                    Q=proper_rotation(rng,k)
                    rot.append(ba(y,vv[(H@(C@Q).T).argmax(1)].tolist()))
                rows.append(dict(model=m,attribute=a,seed=s,k=k,n=sum(bool(t) for t in y),classes=len(v),aligned=aligned,perm=st.mean(perm),rotate=st.mean(rot),chance=100/len(v),permutations=100,rotations=100))
                print(m,a,s,k,aligned,flush=True)
    if args.check: print('Alignment checks passed.');return
    assert len(rows)==(21 if args.model else 63)
    if args.out.exists():raise FileExistsError(args.out)
    with args.out.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
