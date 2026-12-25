"""Metrics for matched reading and deletion controls."""
from collections import Counter
import statistics as st
import numpy as np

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
    return [('none',None,0),(a,d,k),('random',d,k)]
