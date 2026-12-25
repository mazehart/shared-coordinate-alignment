"""Audit saved weights against held-out draws, label sets, and per-class recalls."""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from sca.baselines.gfr.data import D,LAYERS,prepare,load,OLD
import csv,statistics,sys
import numpy as np
import torch
from collections import defaultdict

def verify(d,out):
    saved=load(out/'reading.json')
    snapshots=load(out/'draws.json')
    weights=torch.load(out/'probe.pt',map_location='cpu',weights_only=True)
    assert d['layer']==saved['layer']==weights['layer'] and d['model']==saved['model']==weights['model']
    assert d['attribute']==saved['attribute']==weights['attribute']
    split=saved['train_indices']+saved['val_indices']
    assert len(split)==len(set(split)) and all(d['train_y'][i] for i in split)
    assert len(split)==sum(bool(v) for v in d['train_y'])
    assert saved['best_epoch']==min(saved['history'],key=lambda r:r[2])[0]
    assert saved['best_epoch']<=saved['epochs']<=200
    assert weights['A'].shape[1]==weights['B'].shape[0]==512
    Z=d['x_test']@weights['B'].t()@weights['A'].t()+weights['bias']
    result=[]
    for s,b in enumerate(snapshots):
        sl=slice(s*100,s*100+100)
        assert b['names']==d['test'][sl] and b['labels']==d['test_y'][sl]
        labels=b['labels']
        valid=[i for i,name in enumerate(labels) if name]
        assert set(b['vocabulary'])==set(filter(None,labels))
        assert len(valid)==saved['N'][s] and len(b['vocabulary'])==saved['V'][s]
        assert b['token_ids']==[d['token'][v] for v in b['vocabulary']]
        unique,inv=torch.unique(torch.tensor(b['token_ids']),return_inverse=True)
        W=d['rows'][[d['ids'].index(i) for i in unique.tolist()]]
        scores=torch.nn.functional.normalize(Z[sl],dim=-1)@torch.nn.functional.normalize(W,dim=-1).T
        scores=scores[:,inv]  # shared first tokens must have precisely identical scores
        recalls=defaultdict(list)
        for i in valid:
            y=labels[i]
            winners=torch.where(scores[i]==scores[i].max())[0].tolist()
            assert winners==b['winners'][i],(d['model'],d['attribute'],s,i)
            recalls[y].append(float(b['vocabulary'].index(y) in winners)/len(winners))
        acc=100*statistics.mean(statistics.mean(v) for v in recalls.values())
        assert abs(acc-saved['seed_BA'][s])<1e-8
        result.append(acc)
    assert abs(statistics.mean(result)-saved['BA'])<1e-8
    print('VALID',d['model'],d['attribute'],saved['N'],saved['V'],round(saved['BA'],3),round(saved['SD'],3),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    for m in LAYERS:
        for d in prepare(m):
            out=D/m/d['attribute']
            if (out/'reading.json').exists():
                verify(d,out)
