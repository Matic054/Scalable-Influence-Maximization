# Standalone paper benchmark vendored code. PROVENANCE: IPL modified ALE original research.
# Source: research branch experiment/deepim-cora-native-audit.
"""Reverse-mode gradient of the user's exact modified_ALE / IPL recurrence.

Step x_t = clip(A x_(t-1),0,1), accumulation s_t=s_(t-1)(1-x_t).
Incoming contributions are SUMMED before clipping (not edge-wise noisy OR).
Clipping derivative is zero at and above 1 by convention.
"""
import numpy as np
from numba import njit
from fast_selections import fast_batched

@njit(cache=True)
def ipl_core(n,src,dst,prob,rev,seeds,T):
    x=np.empty((T+1,n),np.float64)
    s=np.empty((T+1,n),np.float64)
    x[0]=seeds
    s[0]=1.-seeds
    for t in range(1,T+1):
        step=np.zeros(n,np.float64)
        for e in range(len(src)):
            step[dst[e]]+=prob[e]*x[t-1,src[e]]
        for v in range(n):
            x[t,v]=min(1.,max(0.,step[v]))
            s[t,v]=s[t-1,v]*(1.-x[t,v])
    influence=np.sum(1.-s[T])
    # Backpropagate through survival and propagation independently.
    adjx=np.zeros((T+1,n),np.float64)
    adjs=np.full(n,-1.,np.float64)
    for t in range(T,0,-1):
        adjx[t]+=-adjs*s[t-1]
        adjs=adjs*(1.-x[t])
        # Clip derivative: positive inputs and outputs strictly below 1.
        weighted=adjx[t].copy()
        # Since input sums are nonnegative, x[t]==1 includes boundary.
        for v in range(n):
            if x[t,v]>=1.:
                weighted[v]=0.
        for e in range(len(src)):
            adjx[t-1,src[e]]+=prob[e]*weighted[dst[e]]
    adjx[0]+=-adjs
    return adjx[0],influence

def ipl_value(g,z,T):
    return float(ipl_core(g.n,g.src,g.dst,g.prob,g.rev,z,int(T))[1])

def ipl_gradient(g,z,T):
    return ipl_core(g.n,g.src,g.dst,g.prob,g.rev,z,int(T))

def ipl_im(g,K,T=5,cap_denom=8):
    nodes,elapsed,meta=fast_batched(g,K,T,ipl_core,scheme="double",
                             cap=max(2,(K+cap_denom-1)//cap_denom))
    return nodes,dict(status="complete",T=T,seconds=elapsed,**meta)
