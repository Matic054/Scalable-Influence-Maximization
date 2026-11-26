# Standalone paper benchmark vendored module.
# PROVENANCE: Original research implementation. Independent Cascade cavity DMP and RR set machinery. Source GraphIC DMP recurrence; IMM follows Tang, Shi and Xiao, SIGMOD 2015.
# Exact inherited source: research branch experiment/deepim-cora-native-audit.
# Any changes relative to upstream are documented in CHANGELOG.md.
"""Directed IC DMP gradients, reverse-reachable sampling, and IMM-style adaptive sampling.

DMP recurrence matches GraphIC.dmp_est (T message updates then terminal node marginal).
No clipped/log approximation: products and derivatives handle q_e=0 exactly.
Numba JIT required for practical benchmarks.
"""
import math
import time
from array import array
from dataclasses import dataclass
import numpy as np
from numba import njit

@njit(cache=True)
def _products(n, m, dst, prob, msg):
    nonzero = np.ones(n, np.float64)
    zero = np.zeros(n, np.int32)
    q = np.empty(m, np.float64)
    for e in range(m):
        z = 1.0 - prob[e] * msg[e]
        if z < 0.0 and z > -1e-12:
            z = 0.0
        q[e] = z
        u = dst[e]
        if z == 0.0:
            zero[u] += 1
        else:
            nonzero[u] *= z
    return nonzero, zero, q

@njit(cache=True)
def _except_one(nz, z, qidx, q):
    if qidx < 0:
        return nz if z == 0 else 0.0
    if z == 0:
        return nz / q if q > 0.0 else 0.0
    if z == 1 and q == 0.0:
        return nz
    return 0.0

@njit(cache=True)
def _dmp_gradient_core(n, src, dst, prob, rev, x, T):
    m = len(src)
    states = np.empty((T+1, m), dtype=np.float64)
    for e in range(m):
        states[0,e] = x[src[e]]
    # The recurrence in GraphIC.dmp_est initializes m0=x[src], then updates T times.
    for t in range(T):
        nz, z, q = _products(n,m,dst,prob,states[t])
        for e in range(m):
            u = src[e]
            g = rev[e]
            cv = _except_one(nz[u],z[u],g, q[g] if g >= 0 else 1.0)
            states[t+1,e] = 1.0 - (1.0-x[u])*cv
    nz,z,q = _products(n,m,dst,prob,states[T])
    grad = np.zeros(n, dtype=np.float64)
    adj = np.zeros(m, dtype=np.float64)
    spread = 0.0
    for u in range(n):
        prod = nz[u] if z[u] == 0 else 0.0
        spread += 1.0-(1.0-x[u])*prod
        grad[u] += prod
    for f in range(m):
        u=dst[f]
        excl=_except_one(nz[u],z[u],f,q[f])
        adj[f]=(1.0-x[u])*prob[f]*excl
    # Backpropagate through time, handling zero incoming q values exactly.
    for t in range(T-1,-1,-1):
        nz,z,q=_products(n,m,dst,prob,states[t])
        nxt = np.zeros(m, np.float64)
        # Direct x contribution and aggregate A_u over outgoing messages.
        A = np.zeros(n, np.float64)
        for e in range(m):
            u=src[e]
            g=rev[e]
            cv=_except_one(nz[u],z[u],g,q[g] if g>=0 else 1.0)
            a=adj[e]
            grad[u] += a*cv
            A[u] += a*cv
        # For z==1, construct derivative for unique zero-factor edge without O(deg^2).
        zero_one_deriv=np.zeros(n,np.float64)
        for e in range(m):
            u=src[e]
            if z[u] != 1:
                continue
            g=rev[e]
            if g>=0 and q[g]==0.0:
                continue  # excluded factor is zero, its product is independent of q_g
            val=nz[u]/q[g] if g>=0 else nz[u]
            zero_one_deriv[u] += adj[e]*val
        # Apply adjoint to each incoming message f (u=dst[f]).
        for f in range(m):
            u=dst[f]
            if x[u]==1.0:
                continue
            g=rev[f]  # outgoing reverse edge (u -> src[f]), if present
            coeff=0.0
            if z[u]==0:
                sub=0.0
                if g>=0:
                    cv=nz[u]/q[f]
                    sub=adj[g]*cv
                coeff=(A[u]-sub)/q[f]
            elif z[u]==1:
                if q[f]==0.0:
                    coeff=zero_one_deriv[u]
                elif g>=0:
                    # Only the outgoing cavity that excludes the unique zero incoming edge survives.
                    # Find that zero edge via its reverse outgoing edge: cached below via scan.
                    pass
            # z >= 2 is handled below, outside this loop using zero-factor pairs.
            nxt[f]=(1.0-x[u])*prob[f]*coeff
        # Additional adjoints for z=1 to nonzero f: only outgoing e whose reverse is zero edge.
        # z=2 to zero f: only outgoing e whose reverse is the *other* zero edge.
        zfirst=np.full(n,-1,np.int64)
        zsecond=np.full(n,-1,np.int64)
        for f in range(m):
            u=dst[f]
            if q[f]==0.0:
                if zfirst[u]<0: zfirst[u]=f
                elif zsecond[u]<0: zsecond[u]=f
        for f in range(m):
            u=dst[f]
            if x[u]==1.0: continue
            if z[u]==1 and q[f]>0.0:
                e=rev[zfirst[u]]
                if e>=0:
                    nxt[f]+=(1.0-x[u])*prob[f]*adj[e]*nz[u]/q[f]
            elif z[u]==2 and q[f]==0.0:
                other=zsecond[u] if f==zfirst[u] else zfirst[u]
                e=rev[other]
                if e>=0:
                    nxt[f]+=(1.0-x[u])*prob[f]*adj[e]*nz[u]
        adj=nxt
    for e in range(m):
        grad[src[e]] += adj[e]
    return grad, spread

@dataclass
class PreparedGraph:
    n: int
    src: np.ndarray
    dst: np.ndarray
    prob: np.ndarray
    rev: np.ndarray
    in_ptr: np.ndarray
    in_src: np.ndarray
    in_prob: np.ndarray
    out_ptr: np.ndarray


def prepare_graph(graph):
    n=int(graph.n)
    src=np.ascontiguousarray(graph.src,dtype=np.int32)
    dst=np.ascontiguousarray(graph.dst,dtype=np.int32)
    p=np.ascontiguousarray(graph.prob,dtype=np.float64)
    # GraphIC canonical edge order sorted lexicographically by source, destination.
    rev=np.ascontiguousarray(graph.ensure_reverse(),dtype=np.int64)
    out_ptr=np.ascontiguousarray(graph.out_indptr,dtype=np.int64)
    order=np.argsort(dst,kind='stable')
    cnt=np.bincount(dst,minlength=n)
    ptr=np.empty(n+1,dtype=np.int64)
    ptr[0]=0; np.cumsum(cnt,out=ptr[1:])
    return PreparedGraph(n,src,dst,p,rev,ptr,np.ascontiguousarray(src[order]),
                         np.ascontiguousarray(p[order]),out_ptr)

def dmp_marginal_gains(g, seeds, T=10):
    x=np.zeros(g.n,dtype=np.float64)
    x[np.asarray(seeds,dtype=np.int64)]=1.0
    return _dmp_gradient_core(g.n,g.src,g.dst,g.prob,g.rev,x,int(T))

def greedy_dmp(g,max_k,T=10):
    chosen=[]; records=[]
    taken=np.zeros(g.n,dtype=bool)
    for j in range(max_k):
        ts=time.perf_counter()
        gain,approx_spread=dmp_marginal_gains(g,chosen,T)
        gain[taken]=-np.inf
        u=int(np.argmax(gain))
        records.append(dict(step=j+1,node=u,estimated_gain=float(gain[u]),
                            estimated_spread_before=float(approx_spread),
                            dmp_step_seconds=time.perf_counter()-ts))
        chosen.append(u); taken[u]=True
    return chosen,records

@njit(cache=True)
def _rr_single(n,ptr,src,prob,seen,queue,stamp,stop_seed=None):
    root=np.random.randint(0,n)
    seen[root]=stamp
    queue[0]=root
    head=0; tail=1
    covered=False
    if stop_seed is not None and stop_seed[root]:
        covered=True
    while head<tail and not covered:
        v=queue[head];head+=1
        for pos in range(ptr[v],ptr[v+1]):
            u=src[pos]
            if seen[u]!=stamp and np.random.random() < prob[pos]:
                seen[u]=stamp
                queue[tail]=u
                tail+=1
                if stop_seed is not None and stop_seed[u]:
                    covered=True
                    break
    return tail,covered

@njit(cache=True)
def _set_random_seed(seed):
    np.random.seed(seed)

class RRStore:
    def __init__(self,g,seed):
        self.g=g
        self.flat=array('i')
        self.ptr=array('Q',[0])
        self.queue=np.empty(g.n,dtype=np.int32)
        self.seen=np.zeros(g.n,dtype=np.int64)
        self.rng_seed=int(seed) % (2**31-1)
        _set_random_seed(self.rng_seed)
    @property
    def count(self):return len(self.ptr)-1
    @property
    def members(self):return len(self.flat)
    def add(self, target, max_members, deadline=None):
        """Returns number added; respects budget before every sample. May overshoot by one RR set."""
        before=self.count
        while self.count<target:
            if self.members>=max_members or (deadline is not None and time.monotonic()>deadline):
                break
            # stamp is safe up to 2^63; sample counts are much smaller.
            ln,_=_rr_single(self.g.n,self.g.in_ptr,self.g.in_src,self.g.in_prob,
                            self.seen,self.queue,self.count+1)
            self.flat.frombytes(self.queue[:ln].tobytes())
            self.ptr.append(len(self.flat))
        return self.count-before

@njit(cache=True)
def _greedy_coverage(n, flat, ptr, K):
    count=np.zeros(n,dtype=np.int64)
    M=len(flat); R=len(ptr)-1
    for h in range(M):count[flat[h]]+=1
    node_ptr=np.zeros(n+1,dtype=np.int64)
    for u in range(n):node_ptr[u+1]=node_ptr[u]+count[u]
    node_occ=np.empty(M,dtype=np.int32)
    cur=node_ptr[:-1].copy()
    for r in range(R):
        for h in range(ptr[r],ptr[r+1]):
            u=flat[h]
            node_occ[cur[u]]=r;cur[u]+=1
    covered=np.zeros(R,dtype=np.uint8)
    chosen=np.empty(K,np.int32)
    coverage=np.empty(K,np.int64)
    cum=0
    for j in range(K):
        winner=np.argmax(count)
        chosen[j]=winner
        for v in range(node_ptr[winner],node_ptr[winner+1]):
            r=node_occ[v]
            if covered[r]:continue
            covered[r]=1;cum+=1
            for h in range(ptr[r],ptr[r+1]):count[flat[h]]-=1
        count[winner]=-1
        coverage[j]=cum
    return chosen,coverage

def coverage_greedy(n,store,K):
    if store.count==0:return [],[]
    f=np.frombuffer(store.flat,dtype=np.int32)
    p=np.frombuffer(store.ptr,dtype=np.uint64).view(np.int64)
    a,b=_greedy_coverage(n,f,p,K)
    return a.tolist(),b.tolist()

def logcomb(n,k):
    return math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)

def _imm_lambdas(n,k,eps,ell):
    """Standard IMM-style lower-bound and final sample-count formulae."""
    ep=eps*math.sqrt(2)
    lnn=math.log(n)
    # IMM (Tang, Shi, Xiao 2015), Eq. (9): include the union bound over all K-subsets.
    # Omitting log C(n,K) severely undersamples the lower-bound stage.
    lbterm=logcomb(n,k) + ell*lnn + math.log(max(1.,math.log2(n)))
    lambda_prime=(2.+2.*ep/3.)*n*lbterm/(ep*ep)
    alpha=math.sqrt(ell*lnn+math.log(2.))
    beta=math.sqrt((1.-1./math.e)*(logcomb(n,k)+ell*lnn+math.log(2.)))
    lambda_star=2.*n*((1.-1./math.e)*alpha+beta)**2/(eps*eps)
    return lambda_prime,lambda_star

def imm(g,K,epsilon=.4,ell=1.,seed=1,max_rr_members=80_000_000,max_rr_sets=2_000_000,
        timeout_seconds=3600):
    """Adaptive IMM-style RR sampling, node selection and metadata.

    Resource caps flag runs as incomplete. Original IMM guarantees require
    full sample budget and a valid martingale analysis; no guarantee is claimed here.
    This is a port, not a copy of the unavailable prior treewidth benchmark's IMM code.
    """
    t0=time.perf_counter();deadline=time.monotonic()+float(timeout_seconds)
    rr=RRStore(g,seed)
    lamprime,lamstar=_imm_lambdas(g.n,K,epsilon,ell)
    LB=1.0; history=[];status='complete'
    max_round=max(1,int(math.log2(g.n))-1)
    for i in range(1,max_round+1):
        x=g.n/(2.**i)
        goal=int(math.ceil(lamprime/x))
        goal=min(goal,max_rr_sets)
        rr.add(goal,max_rr_members,deadline)
        if rr.count<math.ceil(lamprime/x):
            status='rr_budget_exhausted';break
        chosen,coverage=coverage_greedy(g.n,rr,K)
        fraction=coverage[-1]/rr.count
        history.append(dict(stage=i,rr=rr.count,threshold_x=x,coverage_fraction=fraction))
        if g.n*fraction>=(1.+epsilon*math.sqrt(2))*x:
            LB=g.n*fraction/(1.+epsilon*math.sqrt(2))
            break
    target=int(math.ceil(lamstar/LB)) if status=='complete' else 0
    if status=='complete':
        rr.add(min(target,max_rr_sets),max_rr_members,deadline)
        if rr.count<target: status='rr_budget_exhausted'
    if status=='complete':
        chosen,coverage=coverage_greedy(g.n,rr,K)
    else:
        chosen,coverage=[],[]
    t=time.perf_counter()-t0
    return chosen,dict(status=status,total_seconds=t,rr_sets=rr.count,
                       rr_members=rr.members,rr_target=target,lower_bound=LB,
                       epsilon=epsilon,ell=ell,coverage_fraction=(coverage[-1]/rr.count if coverage else None),
                       stages=history)

@njit(cache=True)
def _splitmix64(z):
    z=np.uint64(z)+np.uint64(0x9E3779B97F4A7C15)
    z=(z ^ (z >> np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    z=(z ^ (z >> np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))

@njit(cache=True)
def _cascade_one(n,ptr,dst,prob,seeds,marks,queue,stamp,trial_seed):
    head=0;tail=0
    for v in seeds:
        if marks[v]!=stamp:
            marks[v]=stamp
            queue[tail]=v;tail+=1
    while head<tail:
        u=queue[head];head+=1
        for e in range(ptr[u],ptr[u+1]):
            v=dst[e]
            if marks[v]!=stamp:
                h=_splitmix64(trial_seed ^ np.uint64(e+1))
                draw=float(h >> np.uint64(11))*(1.0/9007199254740992.0)
                if draw < prob[e]:
                    marks[v]=stamp
                    queue[tail]=v;tail+=1
    return tail

@njit(cache=True)
def _paired_eval(n,ptr,dst,prob,a,b,R,seed):
    marks_a=np.zeros(n,np.int64)
    marks_b=np.zeros(n,np.int64)
    queue_a=np.empty(n,np.int32)
    queue_b=np.empty(n,np.int32)
    sum_a=0.;sum_b=0.;sum_d2=0.;sum_d=0.
    for r in range(R):
        key=_splitmix64(np.uint64(seed) ^ np.uint64(r+1))
        xa=_cascade_one(n,ptr,dst,prob,a,marks_a,queue_a,r+1,key)
        xb=_cascade_one(n,ptr,dst,prob,b,marks_b,queue_b,r+1,key)
        d=xa-xb
        sum_a+=xa;sum_b+=xb;sum_d+=d;sum_d2+=d*d
    mean_a=sum_a/R; mean_b=sum_b/R
    var=max(0.0,(sum_d2/R-(sum_d/R)**2))
    return mean_a,mean_b,math.sqrt(var/R)

def evaluate_pair(g,a,b,R,seed):
    a=np.asarray(a,dtype=np.int32)
    b=np.asarray(b,dtype=np.int32)
    return _paired_eval(g.n,g.out_ptr,g.dst,g.prob,a,b,int(R),int(seed))

def diagnostics_rr(g,chosen,seeds_prefix,RR_samples,seed,max_seconds=600):
    """Two independent full-horizon RR sketches validate ALL marginal gains.

    The total budget RR_samples is split equally. Reports the agreement between
    independent RR replicates as an empirical noise floor for Spearman.
    Diagnostics are independent of the RR sketches used by IMM for selection.
    """
    from scipy.stats import spearmanr
    rows=[]
    deadline=time.monotonic()+max_seconds
    for K in seeds_prefix:
        x=np.asarray(chosen[:K],np.int32)
        selected=np.zeros(g.n,np.bool_);selected[x]=True
        gains,_=dmp_marginal_gains(g,x,10)
        halves=[];rr_counts=[]
        for rep in range(2):
            rs=RRStore(g,seed+10007*K+rep*2047)
            each=max(1,int(RR_samples)//2)
            rs.add(each,max(1_000_000,each*min(g.n,150)),deadline)
            if rs.count < each:break
            flat=np.frombuffer(rs.flat,dtype=np.int32)
            ptr=np.frombuffer(rs.ptr,dtype=np.uint64)
            counts=np.zeros(g.n,np.float64)
            for r in range(rs.count):
                block=flat[ptr[r]:ptr[r+1]]
                if selected[block].any():continue
                counts[block]+=1.0
            halves.append(counts*(g.n/rs.count))
            rr_counts.append(rs.count)
        if len(halves)<2:
            rows.append(dict(k=K,status='diagnostics_budget_exhausted',rr_count=sum(rr_counts)))
            continue
        a,b=halves
        mc=.5*(a+b)
        gains[selected]=-np.inf
        eligible=~selected
        best=int(np.argmax(mc))
        picked=int(np.argmax(gains))
        y=mc[eligible];pred=gains[eligible]
        rho=float(spearmanr(pred,y).statistic)
        replicate_rho=float(spearmanr(a[eligible],b[eligible]).statistic)
        rows.append(dict(k=K,status='complete',rr_count=sum(rr_counts),spearman=rho,
                         rr_replicate_spearman=replicate_rho,
                         rmse=float(np.sqrt(np.mean((pred-y)**2))),
                         rr_replicate_rmse=float(np.sqrt(np.mean((a[eligible]-b[eligible])**2))),
                         mean_marginal=float(np.mean(y)),top_estimated=picked,top_mc=best,
                         top_mc_gain=float(mc[best]),top_dmp_true_gain=float(mc[picked]),
                         top_relative_regret=float((mc[best]-mc[picked])/max(mc[best],1e-12))))
    return rows
