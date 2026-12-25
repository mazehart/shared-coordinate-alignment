"""Shared frozen SCA settings. Read from original caches without modifying them."""
import csv, json, statistics as st
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ('llama-8b', 'qwen3-8b', 'glm4-9b')
LAYERS = dict(zip(MODELS, (8, 13, 15)))
SIX = ('country', 'city', 'continent', 'occupation', 'domain', 'gender')
SEVEN = SIX + ('industry',)

def load(p): return json.loads(Path(p).read_text())

def widths(path=HERE/'sca_k.csv'):
    with Path(path).open() as f: rows = list(csv.DictReader(f))
    w = {}
    for m in MODELS:
        for a in SEVEN:
            group = sorted((r for r in rows if (r['model'],r['attribute']) == (m,a)),key=lambda r:int(r['seed']))
            assert [int(r['seed']) for r in group] == [0,1,2]
            ks = {int(r['k_selected']) for r in group}
            assert len(ks) == 1 and 20 <= next(iter(ks)) <= 100
            w[m,a] = (ks.pop(), tuple(float(r['reading_selected']) for r in group), tuple(float(r['reading20']) for r in group))
    assert len(rows)==63
    return w

def ba(y,p):
    assert len(y)==len(p)
    counts=Counter(filter(None,y)); hits=Counter(t for t,r in zip(y,p) if t and t==r)
    assert counts
    return 100*st.mean(hits[t]/n for t,n in counts.items())

def proper_rotation(rng,k):
    q,r=np.linalg.qr(rng.standard_normal((k,k)))
    q *= np.where(np.diag(r)<0,-1.,1.)
    if np.linalg.det(q)<0:q[:,-1]*=-1
    return q

def retention(base,edited):
    def center(x):
        x=np.asarray(x,dtype=np.float64)
        assert np.isfinite(x).all() and x.ndim==2
        x=x-x.mean(1,keepdims=True)
        return x-x.mean(0,keepdims=True)
    x,y=center(base),center(edited)
    den=(x*x).sum(); assert den>0 and x.shape==y.shape
    return float((x*y).sum()/den)

def deletion_rows(a,k,d):
    return [('none',None,0),(a,d,k),('random',d,k),('variance',d,k)]

class Reading:
    def __init__(self,runroot,m):
        import torch
        self.torch=torch; self.m=m; self.R=Path(runroot); self.old=self.R/'lre_six_20261223'
        self.meta=load(self.old/'inputs'/f'{m}.json'); self.layer=self.meta['layer']; assert self.layer==LAYERS[m]
        self.data=load(self.old/'full_read_v1'/f'{m}.json')
        self.states=np.load(self.old/'probe'/f'{m}.npz',allow_pickle=False)
        self.x=torch.from_numpy(self.states['x']).double(); self.lookup={n:i for i,n in enumerate(self.states['names'].tolist())}
        self.words=np.load(self.old/'full_read_v1'/f'words_{m}.npz',allow_pickle=False)
        assert int(self.states['layer'])==int(self.words['layer'])==self.layer
        self.names=self.meta['attrs']['country']['test']; assert len(self.names)==300
        assert all(z['names']==self.names for z in self.data.values())
        refs=load(self.R/self.meta['reference_file'])['people']; assert set(self.names).isdisjoint(p['name'] for p in refs)
        self.w=widths()
    def get(self,a,k=None):
        torch=self.torch; k=k or self.w[self.m,a][0]
        if a=='industry':
            folder=self.R/'industry_7'; q=load(folder/'read'/self.m/'predictions.json'); assert q['names']==self.names
            words=np.load(folder/'read'/self.m/'words.npz',allow_pickle=False)
            t=torch.load(folder/'basis'/self.m/'industry.pt',weights_only=True,map_location='cpu')
            values=words['values'].tolist(); labels=q['labels']
            assert int(words['layer'])==self.layer
        else:
            q=self.data[a]; words=self.words; values=q['values']; labels=q['labels']
            t=torch.load((self.R/self.meta['reference_file']).parent/f'{a}.pt',weights_only=True,map_location='cpu')
        n=len(t['values']); assert values[:n]==t['values']
        U=t['dirs'][self.layer][:,:k].double(); assert U.shape[1]==k
        saved=t['place'][self.layer].double(); stored=min(k,saved.shape[1]);
        mu=self.x[[self.lookup[n] for n in t['names']]].mean(0)@U
        mu[:stored]=saved[:,:stored].mean(0)
        vi={v:i for i,v in enumerate(words['values'].tolist())}
        C=torch.from_numpy(words['x'][[vi[v] for v in values]]).double()@U; C-=C[:n].mean(0)
        H=self.x[[self.lookup[n] for n in self.names]]@U-mu
        assert torch.isfinite(H).all() and torch.isfinite(C).all()
        return H.numpy(),C.numpy(),labels,values,U,mu
    def candidate(self,a,s,k=None):
        H,C,y,v,U,mu=self.get(a,k); start=s*100; y=y[start:start+100]
        ix=sorted({v.index(t) for t in y if t}); assert ix
        return H[start:start+100],C[ix],y,[v[j] for j in ix]

def validate_aligned(R,a,s,H,C,y,v,k):
    predicted=np.array(v)[(H@C.T).argmax(1)].tolist(); score=ba(y,predicted)
    expected=R.w[R.m,a][1 if k==R.w[R.m,a][0] else 2][s]
    assert abs(score-expected)<1e-7,(R.m,a,s,k,score,expected)
    return predicted,score
