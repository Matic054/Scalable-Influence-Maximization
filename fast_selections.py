# Standalone paper benchmark vendored code. PROVENANCE: batching and degree-discount heuristic, paper-specific.
# Source: research branch experiment/deepim-cora-native-audit.
"""Fast exact one-hop greedy and ordinary/corrected DMP/IPL gradient batching.

Numba segment trees support changes to individual candidate scores in O(log n),
removing the old O(n) argmax after *every* chosen seed. They preserve first-index
(np.argmax) tie-breaking. Batch score is the same one-hop ratio correction used
in the earlier orthogonal pilot, updated incrementally.
"""
import math
import time
import numpy as np
from numba import njit
from optimization_methods import _gradient

@njit(cache=True)
def tree_build(values):
    n=len(values)
    width=1
    while width<n: width*=2
    tree=np.full(2*width,-np.inf,np.float64)
    for i in range(n):tree[width+i]=values[i]
    for i in range(width-1,0,-1):
        a=tree[2*i];b=tree[2*i+1]
        tree[i]=a if a>=b else b
    return tree,width

@njit(cache=True)
def tree_best(tree,width):
    if tree[1]==-np.inf:return -1
    pos=1
    while pos<width:
        left=2*pos
        pos=left if tree[left]>=tree[left+1] else left+1
    return pos-width

@njit(cache=True)
def tree_set(tree,width,i,val):
    j=width+i
    tree[j]=val
    j//=2
    while j:
        a=tree[2*j];b=tree[2*j+1]
        old=tree[j]
        new=a if a>=b else b
        tree[j]=new
        if old==new:break
        j//=2

@njit(cache=True)
def _touch(i,marks,stamp,buffer,count):
    if marks[i]!=stamp:
        marks[i]=stamp
        buffer[count]=i
        count+=1
    return count

@njit(cache=True)
def update_onehop(u,dst,prob,out_ptr,in_ptr,in_src,in_prob,r,gain,marks,stamp,buffer):
    count=0
    if r[u]!=0.0:
        delta=-r[u]
        r[u]=0.
        gain[u]+=delta
        count=_touch(u,marks,stamp,buffer,count)
        for f in range(in_ptr[u],in_ptr[u+1]):
            v=in_src[f]
            gain[v]+=in_prob[f]*delta
            count=_touch(v,marks,stamp,buffer,count)
    for e in range(out_ptr[u],out_ptr[u+1]):
        w=dst[e]
        old=r[w]
        new=old*(1.-prob[e])
        delta=new-old
        if delta==0.:continue
        r[w]=new
        gain[w]+=delta
        count=_touch(w,marks,stamp,buffer,count)
        for f in range(in_ptr[w],in_ptr[w+1]):
            v=in_src[f]
            gain[v]+=in_prob[f]*delta
            count=_touch(v,marks,stamp,buffer,count)
    return count

@njit(cache=True)
def _refresh_coverage(tree,width,changed,count,gain,taken):
    for j in range(count):
        v=changed[j]
        tree_set(tree,width,v,-np.inf if taken[v] else gain[v])

@njit(cache=True)
def _refresh_batch(tree,width,changed,count,grad,gain,initial,taken):
    for j in range(count):
        v=changed[j]
        if taken[v]:
            score=-np.inf
        else:
            denom=max(initial[v],1.e-12)
            ratio=max(0.,min(1.,gain[v]/denom))
            score=grad[v]*ratio
        tree_set(tree,width,v,score)


def onehop_init(g):
    r=np.ones(g.n,np.float64)
    gains=1.+np.bincount(g.src,weights=g.prob,minlength=g.n)
    return r,gains


def fast_coverage_greedy(g,K):
    """Exact one-round greedy, tie-equivalent to orthogonal_algorithms.coverage_greedy."""
    t0=time.perf_counter()
    r,gain=onehop_init(g)
    tree,width=tree_build(gain)
    mark=np.zeros(g.n,np.int64)
    changed=np.empty(g.n,np.int32)
    taken=np.zeros(g.n,np.bool_)
    seeds=np.empty(K,np.int32)
    for j in range(K):
        u=tree_best(tree,width)
        if u<0:raise AssertionError('candidate tree empty before K picks')
        seeds[j]=u;taken[u]=True
        count=update_onehop(u,g.dst,g.prob,g.out_ptr,g.in_ptr,g.in_src,g.in_prob,
                            r,gain,mark,j+1,changed)
        _refresh_coverage(tree,width,changed,count,gain,taken)
        tree_set(tree,width,u,-np.inf)
    return seeds.tolist(),time.perf_counter()-t0


def fast_batched(g,K,T,kernel,scheme='fixed',batch=4,alpha=.1,cap=512,
                 trigger=.9,init_batch=2,corrected=True):
    """Gradient batching with optional incremental one-hop overlap correction.

    Ordinary (corrected=False) retains the initial gradient ranking within
    each batch, removing only selected vertices. Corrected (True) rescales
    stale derivatives by the ratio of one-hop surrogate marginal gains.
    BOTH modes recompute the same gradient at the same batch boundaries under
    fixed/linear/double schedules. See the benchmark's ablation tests.


    scheme: fixed, linear (ceil(alpha*(s+1))), double (2,4,8,..),
        trigger (refresh when best candidate one-hop ratio falls below trigger),
        or guarded_double (double after an unbroken batch; halve on early refresh).
    The latter rule is a heuristic; one-hop ratio does not bound DMP gain error.
    """
    if scheme not in ('fixed','linear','double','trigger','guarded_double'):raise ValueError(scheme)
    if not corrected and scheme in ('trigger','guarded_double'):
        raise ValueError('Adaptive one-hop trigger requires corrected=True')
    if not 1<=K<=g.n:raise ValueError(K)
    if not 0<trigger<=1 or not 0<alpha:raise ValueError('bad adaptive parameters')
    t0=time.perf_counter()
    taken=np.zeros(g.n,np.bool_)
    x=np.zeros(g.n,np.float64)
    # Do not charge ordinary batching for correction-only graph updates.
    if corrected:
        r,gain=onehop_init(g)
        mark=np.zeros(g.n,np.int64)
        changed=np.empty(g.n,np.int32)
    selected=[];calls=0;batch_lengths=[]
    ratios=[];initial=None;grad=None
    b=int(init_batch)
    while len(selected)<K:
        grad,_=_gradient(g,x,T,kernel)
        grad=np.asarray(grad,dtype=np.float64).copy()
        grad[taken]=-np.inf
        calls+=1
        initial=np.maximum(gain.copy(),1.e-12) if corrected else None
        scores=grad.copy()
        tree,width=tree_build(scores)
        start=len(selected)
        if scheme=='fixed':target=min(batch,K-start)
        elif scheme=='linear':target=min(cap,max(init_batch,int(math.ceil(alpha*(start+1)))),K-start)
        elif scheme in ('double','guarded_double'):target=min(cap,b,K-start)
        else:target=min(cap,K-start)
        for local in range(target):
            winner=tree_best(tree,width)
            if winner<0:raise AssertionError('candidate tree exhausted')
            ratio=(max(0.,min(1.,gain[winner]/max(initial[winner],1.e-12)))
                   if corrected else 1.0)
            if scheme in ('trigger','guarded_double') and local>=1 and ratio<trigger:
                break
            selected.append(winner)
            if corrected:ratios.append(float(ratio))
            x[winner]=1.;taken[winner]=True
            if corrected:
                count=update_onehop(winner,g.dst,g.prob,g.out_ptr,g.in_ptr,g.in_src,g.in_prob,
                                     r,gain,mark,len(selected),changed)
                _refresh_batch(tree,width,changed,count,grad,gain,initial,taken)
            tree_set(tree,width,winner,-np.inf)
        if len(selected)==start:raise AssertionError('batch did not make progress')
        batch_lengths.append(len(selected)-start)
        if scheme=='double':b=min(cap,2*b)
        if scheme=='guarded_double':
            b=min(cap,2*b) if len(selected)-start==target else max(2,b//2)
    return selected,time.perf_counter()-t0,dict(gradient_calls=calls,
        batches=batch_lengths,mean_batch=float(np.mean(batch_lengths)),
        max_batch=int(max(batch_lengths)),mean_onehop_ratio=(float(np.mean(ratios)) if corrected else None),
        lowest_onehop_ratio=(float(min(ratios)) if corrected else None),scheme=scheme,
        batch=batch,alpha=alpha,cap=cap,trigger=trigger,init_batch=init_batch,
        correction=('onehop_ratio' if corrected else 'none'),
        corrected=bool(corrected))


@njit(cache=True)
def _rr_segment_coverage(n,flat,ptr,K):
    """Exact RR coverage greedy with O(log n) max + decrement per indexed membership."""
    count=np.zeros(n,np.int64)
    M=len(flat);R=len(ptr)-1
    for h in range(M):count[flat[h]]+=1
    node_ptr=np.zeros(n+1,np.int64)
    for u in range(n):node_ptr[u+1]=node_ptr[u]+count[u]
    node_occ=np.empty(M,np.int32)
    cur=node_ptr[:-1].copy()
    for r in range(R):
        for h in range(ptr[r],ptr[r+1]):
            u=flat[h];node_occ[cur[u]]=r;cur[u]+=1
    tree,width=tree_build(count.astype(np.float64))
    covered=np.zeros(R,np.uint8)
    chosen=np.empty(K,np.int32)
    coverage=np.empty(K,np.int64)
    cum=0
    for j in range(K):
        winner=tree_best(tree,width)
        chosen[j]=winner
        for v in range(node_ptr[winner],node_ptr[winner+1]):
            r=node_occ[v]
            if covered[r]:continue
            covered[r]=1;cum+=1
            for h in range(ptr[r],ptr[r+1]):
                node=flat[h]
                count[node]-=1
                tree_set(tree,width,node,float(count[node]))
        tree_set(tree,width,winner,-np.inf)
        coverage[j]=cum
    return chosen,coverage


def rr_coverage_fast(n,store,K,threshold=64):
    from base_engine import coverage_greedy
    if not store.count:return [],[]
    if K<=threshold:return coverage_greedy(n,store,K)
    flat=np.frombuffer(store.flat,dtype=np.int32)
    ptr=np.frombuffer(store.ptr,dtype=np.uint64).view(np.int64)
    a,b=_rr_segment_coverage(n,flat,ptr,K)
    return a.tolist(),b.tolist()


@njit(cache=True)
def _weighted_degree_discount_core(n,out_ptr,dst,prob,weighted_out,K):
    """Incoming-probability-discounted weighted degree, not Chen's uniform-p DD.

    score(u | S) = P(u not directly activated by S) * (1 + sum_{u->v} p_uv).
    Ignores outgoing overlap, unlike fast_coverage_greedy's exact one-hop
    marginal; designed as a deliberately simple O(sum chosen outdegree log n)
    baseline under fully heterogeneous per-edge probabilities.
    """
    base=1.+weighted_out
    r=np.ones(n,np.float64)
    scores=base.copy()
    tree,width=tree_build(scores)
    chosen=np.empty(K,np.int32)
    selected=np.zeros(n,np.uint8)
    for j in range(K):
        u=tree_best(tree,width)
        if u<0:raise AssertionError('No candidate left')
        chosen[j]=u;selected[u]=1
        r[u]=0.;tree_set(tree,width,u,-np.inf)
        for e in range(out_ptr[u],out_ptr[u+1]):
            v=dst[e]
            if selected[v]:continue
            r[v]*=(1.-prob[e])
            tree_set(tree,width,v,r[v]*base[v])
    return chosen


def weighted_degree_discount(g,K):
    """Probability-weighted degree with incoming-neighbor discount."""
    if not 1<=K<=g.n:raise ValueError('Invalid K')
    t0=time.perf_counter()
    score=np.bincount(g.src,weights=g.prob,minlength=g.n)
    seeds=_weighted_degree_discount_core(g.n,g.out_ptr,g.dst,g.prob,score,K)
    return seeds.tolist(),dict(status='complete',seconds_internal=time.perf_counter()-t0,
                 discount='incoming_direct_activation',
                 ignores_outgoing_overlap=True,
                 score='direct_survival(u)*(1+weighted_outdegree(u))')
