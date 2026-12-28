"""Balanced reading accuracy and random rotations."""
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
