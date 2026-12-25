"""Fixed-layer project adapter for the unmodified GFR per-relation probe."""
# Upstream: https://github.com/shauli-ravfogel/geometric-recall-neurips @ 7011b785877e855ed9d1b63c0ce10be1b7ae2038 (probe package).
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from baselines.gfr.data import D,prepare,save,LAYERS,load
import sys
sys.path.insert(0, str(artifact('gfr_matched/read')))
from probe.data import Example,get_split
from probe.probes import fit_per_relation
from probe.metrics import rank_predictions
import numpy as np
import torch
import argparse,statistics,time,fcntl,os

def inputs(d):
    a=d['attribute']
    examples=[Example(n,a,t or '',n) for n,t in zip(d['ref'],d['train_y'])]
    tr,va=get_split('subject',examples,test_fraction=0.2,seed=42)
    assert tr.sum()==2400 and va.sum()==600 and not (tr&va).any()
    valid=np.array([bool(t) for t in d['train_y']])
    train=np.where(tr&valid)[0]
    val=np.where(va&valid)[0]
    lookup={i:j for j,i in enumerate(d['ids'])}
    Y=d['rows'][[lookup[d['token'][v]] if v else 0 for v in d['train_y']]].numpy()
    Y[~valid]=0.
    return examples,train,val,Y

def score(d,pred):
    assert len(pred)==300 and np.isfinite(pred).all()
    lookup={i:j for j,i in enumerate(d['ids'])}
    P=pred/np.maximum(np.linalg.norm(pred,axis=-1,keepdims=True),1e-12)
    batches=[]
    for s in range(3):
        sl=slice(s*100,s*100+100)
        labels=d['test_y'][sl]
        v=list(dict.fromkeys(filter(None,labels)))
        ids=[d['token'][z] for z in v]
        rows=d['rows'][[lookup[i] for i in ids]].numpy()
        E=rows/np.linalg.norm(rows,axis=-1,keepdims=True)
        scores=P[sl]@E.T
        assert np.isfinite(scores).all()
        win=scores==scores.max(axis=1,keepdims=True)
        ix=[i for i,y in enumerate(labels) if y]
        y=np.array([v.index(labels[i]) for i in ix])
        credits=win[ix,y]/win.sum(axis=1)[ix]
        ba=100*np.mean(np.bincount(y,weights=credits)/np.bincount(y))
        assert np.isfinite(ba)
        # Check candidate ranking against upstream's untied rank, then split ties across strings.
        ranks=rank_predictions(pred[sl][ix],E,y)
        assert np.array_equal(ranks==0,credits>0)
        batches.append(dict(seed=s,BA=float(ba),N=len(ix),V=len(v),unique_ids=len(set(ids)),names=d['test'][sl],
                            labels=labels,vocabulary=v,token_ids=ids,winners=[np.flatnonzero(row).tolist() for row in win],
                            valid_indices=ix,credits=credits.tolist()))
    return batches

def fit(d,smoke):
    m,a,l=d['model'],d['attribute'],d['layer']
    out=D/('smoke' if smoke else '.')/m/a
    out.mkdir(parents=True,exist_ok=True)
    with (out/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not smoke and (out/'reading.json').is_file():return
        examples,train,val,Y=inputs(d)
        torch.manual_seed(42)
        st=time.monotonic()
        print(time.ctime(),'start',m,a,l,len(train),len(val),flush=True)
        models,check,history=fit_per_relation(examples,train,val,{l:d['x'].numpy()},Y,eval_layers=[l],rank=512,d_out=Y.shape[1],lr=1.e-3,weight_decay=1.e-3,epochs=3 if smoke else 200,loss_fn='cosine',temperature=.07,batch_size=64,device='cpu')
        probe=models[a,l].eval()
        hist=history[a,l]
        assert np.isfinite(hist).all()
        with torch.no_grad():
            pred=probe(d['x_test']).numpy()
            assert np.array_equal(check[a,l],probe(d['x'][val]).numpy())
        batches=score(d,pred)
        ba=[z['BA'] for z in batches]
        result=dict(model=m,attribute=a,layer=l,BA=statistics.mean(ba),SD=statistics.stdev(ba),seed_BA=ba,
                    N=[z['N'] for z in batches],V=[z['V'] for z in batches],unique_ids=[z['unique_ids'] for z in batches],
                    n_train=len(train),n_val=len(val),best_epoch=min(hist,key=lambda r:r[2])[0],
                    epochs=hist[-1][0],history=hist,seconds=time.monotonic()-st,
                    train_indices=train.tolist(),val_indices=val.tolist(),split_seed=42,torch_seed=42,torch_version=str(torch.__version__),threads=torch.get_num_threads())
        torch.save(dict(**probe.state_dict(),model=m,attribute=a,layer=l),out/'probe.pt.tmp')
        (out/'probe.pt.tmp').replace(out/'probe.pt')
        save(out/'draws.json',batches)
        save(out/'reading.json',result)
        print(time.ctime(),'done',m,a,ba,round(result['seconds'],2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=LAYERS)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--industry-only',action='store_true')
    args=p.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS',4)))
    torch.set_num_interop_threads(1)
    for d in prepare(args.model,args.industry_only):
        fit(d,args.smoke)
        if args.smoke:break
