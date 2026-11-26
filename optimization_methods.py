# Standalone paper benchmark vendored code. PROVENANCE: DMP surrogate selection.
# Source: research branch experiment/deepim-cora-native-audit.
"""Optimization approaches for finite-horizon cavity DMP.

All selection methods optimize the *same* DMP_T surrogate; independent MC
comparison is done in optimization_pilot.py. DMP uses T message rounds plus a
terminal marginal computation (following GraphIC.dmp_est).

DMP is DR-submodular with respect to its continuous *initial probabilities*:
its derivatives provide coordinate-wise upper bounds on its own finite gains.
This is not a certification against the true IC influence function.
"""
import time
import numpy as np
from numba import njit
from base_engine import _products, _except_one, _dmp_gradient_core
from optimized_dmp import _core_nozero


@njit(cache=True)
def _forward_spread(n, src, dst, prob, rev, x, T):
    """Exactly same DMP objective as _dmp_gradient_core, without reverse mode.

    Uses the same nonzero/zero-count products as reference. Fully supports p=1
    and x=1, and keeps only two m-length message vectors at once.
    """
    m=len(src)
    msg=np.empty(m, np.float64)
    nxt=np.empty(m, np.float64)
    for e in range(m): msg[e]=x[src[e]]
    for t in range(T):
        nz,z,q=_products(n,m,dst,prob,msg)
        for e in range(m):
            u=src[e]; g=rev[e]
            cav=_except_one(nz[u],z[u],g,q[g] if g>=0 else 1.0)
            nxt[e]=1.0-(1.0-x[u])*cav
        msg,nxt=nxt,msg
    nz,z,q=_products(n,m,dst,prob,msg)
    total=0.0
    for u in range(n):
        prod=nz[u] if z[u]==0 else 0.0
        total+=1.0-(1.0-x[u])*prod
    return total


def objective(g, x, T):
    return float(_forward_spread(g.n,g.src,g.dst,g.prob,g.rev,x,int(T)))


def choose_kernel(g,mode):
    if mode not in ('optimized','reference'):
        raise ValueError(mode)
    if mode=='optimized' and len(g.prob) and np.max(g.prob)<1.0:
        return _core_nozero
    return _dmp_gradient_core


def _gradient(g,x,T,kernel):
    return kernel(g.n,g.src,g.dst,g.prob,g.rev,x,int(T))


def gradient_greedy(g,K,T,q,kernel):
    x=np.zeros(g.n, np.float64)
    chosen=[]; logs=[]; taken=np.zeros(g.n,np.bool_)
    start=time.perf_counter()
    for j in range(K):
        grad,base=_gradient(g,x,T,kernel)
        grad[taken]=-np.inf
        u=int(np.argmax(grad)); score=float(grad[u])*q
        x[u]=q;taken[u]=True;chosen.append(u)
        logs.append({'step':j+1,'node':u,'score':score,'elapsed':time.perf_counter()-start})
    return chosen,dict(steps=logs,gradient_calls=K,forward_calls=0,
                       certified=None,elapsed=time.perf_counter()-start)


def bounded_greedy(g,K,T,q,kernel,max_verifications=0,bound_tolerance=2e-9):
    """Exact *discrete surrogate* greedy if max_verifications=0 (unlimited).

    For every currently unchosen v, Delta_hat(v) <= q*partial_v Fhat(x).
    Prune only when the best verified finite difference exceeds every
    unverified derivative bound. No claims about true MC marginal gains.
    """
    x=np.zeros(g.n,np.float64)
    chosen=[];logs=[];taken=np.zeros(g.n,np.bool_)
    total_evals=0;all_certified=True
    start=time.perf_counter()
    for j in range(K):
        grad,base=_gradient(g,x,T,kernel)
        ub=q*np.asarray(grad)
        ub[taken]=-np.inf
        order=np.argsort(-ub, kind='stable')
        best=-np.inf;winner=-1;checks=0
        certified=False
        max_count=(max_verifications if max_verifications>0 else g.n-j)
        for pos, u_np in enumerate(order):
            if pos >= max_count:break
            u=int(u_np)
            if ub[u] == -np.inf:break
            if winner>=0 and best+bound_tolerance*max(1.,abs(best))>=ub[u]:
                certified=True;break
            x[u]=q
            new=objective(g,x,T)
            x[u]=0.
            value=new-base
            checks+=1
            # Bound check independent of pruning for diagnosing implementation.
            if value>ub[u]+5e-7*max(1.,abs(base),abs(value)):
                raise AssertionError(f'DMP bound violated: T={T} q={q} '
                     f'node={u}, derivativeUB={ub[u]}, finitegain={value}')
            if value>best+1e-12:
                best=value;winner=u
        else:
            certified=True  # Exhausted all available candidates.
        if winner<0:raise RuntimeError('No candidate verified')
        # If loop ended at verification budget, certification might still hold:
        remaining=order[checks:]
        remaining=remaining[~taken[remaining]]
        if len(remaining)==0 or (best+bound_tolerance*max(1.,abs(best))>=ub[remaining[0]]):
            certified=True
        all_certified &= certified
        x[winner]=q;chosen.append(winner);taken[winner]=True;total_evals+=checks
        logs.append({'step':j+1,'node':winner,'score':float(best),
           'derivative_ub':float(ub[winner]),'evaluations':checks,
           'certified':bool(certified),'elapsed':time.perf_counter()-start})
    return chosen,dict(steps=logs,gradient_calls=K,forward_calls=total_evals,
                       certified=bool(all_certified),elapsed=time.perf_counter()-start)


def project_budget(y,K,iterations=52):
    """Euclidean projection onto [0,1]^n intersect sum(x)<=K."""
    z=np.clip(y,0.,1.)
    if float(z.sum())<=K+1e-12:return z
    lo=float(np.min(y)-1.)
    hi=float(np.max(y))
    for _ in range(iterations):
        tau=.5*(lo+hi)
        s=float(np.clip(y-tau,0.,1.).sum())
        if s>K:lo=tau
        else:hi=tau
    return np.clip(y-hi,0.,1.)


def _outdegree_init(g,K):
    score=np.bincount(g.src,weights=g.prob,minlength=g.n)
    top=np.argsort(-score,kind='stable')[:K]
    x=np.zeros(g.n,np.float64);x[top]=1.
    return x


def _topk(x,K):
    return np.argsort(-x,kind='stable')[:K].astype(np.int32).tolist()


def projected_gradient(g,K,T,kernel,iterations=(1,3,5,10,20),step=0.3,
                       starts=('uniform','degree'),seed=123,q=1.):
    """Projected gradient ascent on capped simplex; save rounded snapshots.

    Each gradient step normalizes by the current max derivative. Top-k rounding
    is heuristic: DMP's extension isn't multilinear, so relaxation values need
    not be attainable by a discrete solution. No MC decisions made here.
    """
    assert iterations and min(iterations)>0
    results=[]
    for method in starts:
        if method=='uniform':
            x=np.full(g.n,K/g.n,np.float64)
        elif method=='degree':
            x=_outdegree_init(g,K)
        elif method=='random':
            x=np.zeros(g.n,np.float64)
            x[np.random.default_rng(seed).choice(g.n,K,replace=False)]=1.
        else:raise ValueError(method)
        start=time.perf_counter()
        for it in range(1,max(iterations)+1):
            grad,spread=_gradient(g,q*x,T,kernel)
            grad*=q
            scale=max(1e-12, float(np.max(grad)))
            x=project_budget(x+(step/scale)*grad,K)
            if it in iterations:
                chosen=_topk(x,K)
                results.append((f'PGD_{method}_J{it}',chosen,
                   dict(iterations=it,start=method,gradient_calls=it,forward_calls=0,
                        mass=float(x.sum()),fractional_coordinates=int(np.sum((x>1e-7)&(x<1.-1e-7))),
                        relaxed_objective=objective(g,q*x,T),
                        elapsed=time.perf_counter()-start)))
    return results


def penalized_gradient(g,K,T,kernel,iterations=(1,3,5,10,20),step=.3,
                       starts=('uniform','degree'),seed=123,q=1.):
    """Numerically optimize Fhat(x)-lambda*sum(x), then round top K.

    Lambda anchored to empty-set Kth singleton derivative. This does NOT solve
    the discrete cardinality problem or ensure fractional solution has mass K.
    """
    zero=np.zeros(g.n,np.float64)
    initial,_=_gradient(g,zero,T,kernel)
    initial*=q
    order=np.sort(initial)
    lam=float(order[-K]) if K <= g.n else 0.
    results=[]
    for method in starts:
        if method=='uniform':x=np.full(g.n,K/g.n,np.float64)
        elif method=='degree':x=_outdegree_init(g,K)
        elif method=='random':
            x=np.zeros(g.n,np.float64)
            x[np.random.default_rng(seed).choice(g.n,K,replace=False)]=1.
        else:raise ValueError(method)
        start=time.perf_counter()
        for it in range(1,max(iterations)+1):
            grad,_=_gradient(g,q*x,T,kernel)
            grad*=q
            scale=max(1e-12,float(np.max(initial)))
            x=np.clip(x+(step/scale)*(grad-lam),0.,1.)
            if it in iterations:
                chosen=_topk(x,K)
                results.append((f'PEN_{method}_J{it}',chosen,
                    dict(iterations=it,start=method,gradient_calls=it+1,forward_calls=0,
                         lambda_=lam,mass=float(x.sum()),
                         fractional_coordinates=int(np.sum((x>1e-7)&(x<1.-1e-7))),
                         relaxed_objective=objective(g,q*x,T),
                         elapsed=time.perf_counter()-start)))
    return results
