# Standalone paper benchmark vendored code. PROVENANCE: ALE finite walk-sum original research.
# Source: research branch experiment/deepim-cora-native-audit.
"""Exact top-K influence maximization for finite-horizon linear ALE/IPL.

Adjacency convention A[v,u] = p(u->v). Then
  sigma_ALE(S) = 1^T sum_{t=0}^T A^t 1_S
and the optimal cardinality-K set consists of the K largest entries of
  c = sum_{t=0}^T (A^T)^t 1.
Walks and overlapping influence are deliberately counted repeatedly.
"""
import time
import numpy as np
from numba import njit

@njit(cache=True)
def _ale_scores(n,src,dst,prob,T):
    v=np.ones(n,np.float64)
    scores=v.copy()
    for t in range(T):
        nxt=np.zeros(n,np.float64)
        for e in range(len(src)):
            nxt[src[e]]+=prob[e]*v[dst[e]]
        scores+=nxt
        v=nxt
    return scores

def ale_im(g,K,T=5):
    if not 1<=K<=g.n or T<0:
        raise ValueError("Invalid K or T")
    t0=time.perf_counter()
    scores=_ale_scores(g.n,g.src,g.dst,g.prob,T)
    t1=time.perf_counter()
    if K==g.n:
        order=np.argsort(-scores,kind="stable")
    else:
        cut=np.partition(scores,g.n-K)[g.n-K]
        above=np.flatnonzero(scores>cut)
        equal=np.flatnonzero(scores==cut)[:K-len(above)]
        order=np.concatenate((above,equal))
        order=order[np.lexsort((order,-scores[order]))]
    return order.astype(np.int32).tolist(),{
        "status":"complete","T":T,"scores_seconds":t1-t0,
        "selection_seconds":time.perf_counter()-t1,
        "seconds":time.perf_counter()-t0,
        "score_min":float(scores.min()),"score_max":float(scores.max()),
        "score_sum":float(scores.sum())}
