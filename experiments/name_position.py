"""Appendix F at frozen k*. Same six attributes and seed-zero 100 names."""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
import argparse,csv,runpy,sys
from pathlib import Path
import numpy as np
import torch
from experiments.reading_data import Reading,MODELS,SIX,ba,validate_aligned,HERE

def main():
    p=argparse.ArgumentParser();p.add_argument('model',choices=MODELS);p.add_argument('--runs',type=Path,default=HERE.parents[1]);p.add_argument('--out',type=Path);p.add_argument('--check',action='store_true');args=p.parse_args()
    torch.set_num_threads(8);torch.set_num_interop_threads(1)
    m=args.model;R=Reading(args.runs,m); d=R.layer; names=R.names[:100]
    from preprocessing.position_prompts import WORDINGS as W
    if args.check:
        for a in SIX:
            H,C,y,v=R.candidate(a,0);validate_aligned(R,a,0,H,C,y,v,R.w[m,a][0]);assert 'end' in W[a]
        print(m,'position cache and templates passed');return
    from transformers import AutoTokenizer,AutoModelForCausalLM,AutoConfig
    from common.models import SUBJECTS
    path=SUBJECTS[m];tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    cfg=AutoConfig.from_pretrained(path,local_files_only=True);cfg.num_hidden_layers=d
    if getattr(cfg,'layer_types',None):cfg.layer_types=cfg.layer_types[:d]
    model=AutoModelForCausalLM.from_pretrained(path,config=cfg,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').model.eval();model.norm=torch.nn.Identity()
    prefix=(tok.bos_token or '\n')+' ';enc=lambda s:tok(s,add_special_tokens=False)['input_ids']
    def extract(t):
        before,after=t.split('{n}');ids=[enc(prefix+before+n) for n in names]
        assert all(enc(prefix+before+n+after)[:len(u)]==u for u,n in zip(ids,names))
        out=[]
        with torch.inference_mode():
            for i in range(0,len(ids),25):
                batch=ids[i:i+25];width=max(map(len,batch));b=torch.tensor([u+[0]*(width-len(u)) for u in batch]);out.append(model(b,use_cache=False).last_hidden_state[range(len(batch)),[len(u)-1 for u in batch]].double())
        return torch.cat(out)
    cache=R.x[[R.lookup[n] for n in names]];first=extract(W['country']['first']);print('first-state max difference',float((first-cache).abs().max()),flush=True)
    rows=[]
    for a in SIX:
        k=R.w[m,a][0]; H,C,labels,values,U,mu=R.get(a,k);y=labels[:100];ix=sorted({values.index(t) for t in y if t});v=[values[j] for j in ix];C=C[ix]
        pf,score=validate_aligned(R,a,0,H[:100],C,y,v,k)
        # Original position agreement uses the cached first state. Fresh first is diagnostic only.
        pe=np.array(v)[(((extract(W[a]['end'])@U-mu).numpy())@C.T).argmax(1)].tolist()
        fresh=np.array(v)[(((first@U-mu).numpy())@C.T).argmax(1)].tolist()
        print(m,a,k,score,ba(y,pe),'first pred agreement',sum(x==z for x,z in zip(fresh,pf)),flush=True)
        rows.extend(dict(model=m,layer=d,attribute=a,k=k,seed=0,person_idx=i,first=f,end=e,label_valid=int(bool(b)),label=b,same=int(f==e)) for i,(f,e,b) in enumerate(zip(pf,pe,y)))
    assert len(rows)==600
    out=args.out or HERE/f'position_{m}.csv'
    with out.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
