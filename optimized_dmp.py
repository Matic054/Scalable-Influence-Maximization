# Standalone paper benchmark vendored code. PROVENANCE: cavity DMP gradients, Lokhov and Saad methods.
# Source: research branch experiment/deepim-cora-native-audit.
"""Optional algebraically equivalent p_e<1 specialization of GraphIC.dmp_est adjoint.

For p_e == 1 dispatch to the reference's zero-factor-safe implementation.
Memory: (T+1)*(m+n)*8 bytes for messages and cached incoming products,
plus O(m+n) workspace. No changes to the DMP recurrence, objective, or T.
"""
import time
import numpy as np
from numba import njit
from base_engine import _dmp_gradient_core

@njit(cache=True)
def _core_nozero(n,src,dst,prob,rev,x,T):
    m=len(src)
    states=np.empty((T+1,m),np.float64)
    products=np.empty((T+1,n),np.float64)
    for e in range(m):
        states[0,e]=x[src[e]]
    # Store forward products directly in their final rows: no per-round temp.
    for t in range(T+1):
        prod=products[t]
        for u in range(n):
            prod[u]=1.0
        for f in range(m):
            prod[dst[f]] *= 1.0-prob[f]*states[t,f]
        if t<T:
            for e in range(m):
                u=src[e];r=rev[e]
                cavity=prod[u]
                if r>=0:
                    cavity /= 1.0-prob[r]*states[t,r]
                states[t+1,e]=1.0-(1.0-x[u])*cavity
    grad=products[T,:].copy()
    spread=0.0
    for u in range(n):
        spread+=1.0-(1.0-x[u])*products[T,u]
    adj=np.empty(m,np.float64)
    for f in range(m):
        u=dst[f]
        adj[f]=(1.0-x[u])*prob[f]*products[T,u]/(1.0-prob[f]*states[T,f])
    # Reuse scratch arrays throughout reverse propagation instead of allocating
    # m-length adjoints and n-length node accumulators at every timestep.
    nxt=np.empty(m,np.float64)
    A=np.empty(n,np.float64)
    for t in range(T-1,-1,-1):
        P=products[t]
        for u in range(n): A[u]=0.0
        for e in range(m):
            u=src[e];r=rev[e]
            cavity=P[u]
            if r>=0: cavity /= 1.0-prob[r]*states[t,r]
            A[u]+=adj[e]*cavity
        # Accumulate adjoint direct x contributions once per vertex, not twice
        # per outgoing edge as in the reference zero-aware implementation.
        for u in range(n): grad[u]+=A[u]
        for f in range(m):
            u=dst[f];qf=1.0-prob[f]*states[t,f]
            value=A[u]
            if rev[f]>=0:
                value-=adj[rev[f]]*(P[u]/qf)
            nxt[f]=(1.0-x[u])*prob[f]*value/qf
        adj,nxt=nxt,adj
    for e in range(m):grad[src[e]]+=adj[e]
    return grad,spread

def gradient(g,x,T,mode='reference'):
    if mode=='optimized' and len(g.prob) and np.max(g.prob)<1.0:
        return _core_nozero(g.n,g.src,g.dst,g.prob,g.rev,x,int(T))
    if mode not in ('optimized','reference'):
        raise ValueError(f'Unknown DMP mode: {mode}')
    return _dmp_gradient_core(g.n,g.src,g.dst,g.prob,g.rev,x,int(T))

def greedy(g,K,T=10,mode='reference',q=1.0):
    if K>=g.n or K<1:raise ValueError('K must be in [1,n)')
    if mode not in ('reference','optimized'):
        raise ValueError(f'Unknown DMP mode: {mode}')
    # Inspect p_e<1 once per greedy run, rather than scanning the entire
    # edge-probability array K times.
    kernel=_core_nozero if mode=='optimized' and len(g.prob) and np.max(g.prob)<1.0 else _dmp_gradient_core
    x=np.zeros(g.n,np.float64)
    selected=np.zeros(g.n,np.bool_)
    nodes=[];steps=[];cum=0.0
    for j in range(K):
        t0=time.perf_counter()
        gains,spread=kernel(g.n,g.src,g.dst,g.prob,g.rev,x,int(T))
        gains[selected]=-np.inf
        u=int(np.argmax(gains))
        cum+=time.perf_counter()-t0
        nodes.append(u)
        selected[u]=True
        x[u]=q
        steps.append({'node':u,'step':j+1,'elapsed':cum,'gain':float(gains[u])*q,'spread_before':spread})
    return nodes,steps
