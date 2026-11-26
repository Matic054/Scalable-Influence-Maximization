# Standalone paper benchmark vendored module.
# PROVENANCE: Synthetic graphs: Erdos-Renyi (1959), Barabasi-Albert (1999), Watts-Strogatz (1998), stochastic block model (Holland-Laskey-Leinhardt 1983).
# Exact inherited source: research branch experiment/deepim-cora-native-audit.
# Any changes relative to upstream are documented in CHANGELOG.md.
"""Sparse, array-only synthetic generators suitable for million-node IC graphs.

Avoid NetworkX's multi-gigabyte Python-object overhead at n ~ 1e6.
All graphs use the canonical GraphIC.ICGraph interface through base_datasets.
"""
import numpy as np
from base_datasets import graph_from_edges, add_probabilities


def _unique_edges(n, src, dst):
    src=np.asarray(src,dtype=np.int32)
    dst=np.asarray(dst,dtype=np.int32)
    ok=src!=dst
    keys=np.unique(src[ok].astype(np.int64)*n+dst[ok].astype(np.int64))
    return (keys//n).astype(np.int32), (keys%n).astype(np.int32)


def _er(n, avg, rng):
    """Directed G(n,m), uniform distinct arcs, no source-label trimming bias."""
    goal = min(int(n)*int(avg), int(n)*(int(n)-1))
    # Uniform sampling without replacement in batches; preserve the sampling
    # order when accepting novel edges, rather than sorting-and-truncating.
    chosen = set()
    result = np.empty(goal, dtype=np.int64)
    count = 0
    while count < goal:
        batch = min(max(4096, (goal-count)*2), 1_000_000)
        src = rng.integers(n, size=batch, dtype=np.int64)
        dst = rng.integers(n, size=batch, dtype=np.int64)
        for u,v in zip(src,dst):
            if u==v: continue
            key = int(u)*n+int(v)
            if key not in chosen:
                chosen.add(key)
                result[count] = key
                count += 1
                if count == goal: break
    return (result//n).astype(np.int32), (result%n).astype(np.int32)


def _ba(n,avg,rng):
    # Standard preferential-attachment undirected BA, expanded into two arcs.
    attach=max(1,avg//2)
    assert n>attach+1
    s=np.empty(2*attach*n+attach*attach,dtype=np.int32)
    d=np.empty_like(s)
    pool=np.empty(2*attach*n+attach*attach,dtype=np.int32)
    pos=0;used=0
    # Initial clique of size attach+1
    for a in range(attach+1):
        for b in range(a+1,attach+1):
            s[pos]=a;d[pos]=b;pos+=1
            s[pos]=b;d[pos]=a;pos+=1
            pool[used]=a;pool[used+1]=b;used+=2
    for v in range(attach+1,n):
        chosen=set()
        while len(chosen)<attach:
            u=int(pool[int(rng.integers(used))]);chosen.add(u)
        for u in chosen:
            s[pos]=v;d[pos]=u;pos+=1
            s[pos]=u;d[pos]=v;pos+=1
            pool[used]=u;pool[used+1]=v;used+=2
    return s[:pos],d[:pos]


def _ws(n,avg,rng,rewiring=.15):
    # Undirected WS ring lattice + independent single-direction rewiring,
    # then bidirectional representation. Loop and duplicate removal downstream.
    k=max(2,avg//2*2)
    s=[];d=[]
    vertices=np.arange(n,dtype=np.int32)
    for h in range(1,k//2+1):
        targets=(vertices+h)%n
        mask=rng.random(n)<rewiring
        targets[mask]=rng.integers(n,size=int(mask.sum()),dtype=np.int32)
        s.append(vertices.copy());d.append(targets)
    a=np.concatenate(s);b=np.concatenate(d)
    # Canonicalize *undirected* pairs before expanding, otherwise a rewired
    # pair that already exists in the opposite direction produces duplicate arcs.
    ok=a!=b
    u=np.minimum(a[ok],b[ok]).astype(np.int64)
    v=np.maximum(a[ok],b[ok]).astype(np.int64)
    pairs=np.unique(u*n+v)
    a=(pairs//n).astype(np.int32)
    b=(pairs%n).astype(np.int32)
    return np.concatenate((a,b)),np.concatenate((b,a))


def _sbm(n,avg,rng,ratio=10.0,num_blocks=4):
    # Directed SBM with block-pair edge *counts* matching expected Bernoulli
    # edge counts, and within:between pairwise probabilities ratio ~10.
    sizes=np.full(num_blocks,n//num_blocks,dtype=np.int64)
    sizes[-1]+=n-int(sizes.sum())
    starts=np.r_[0,np.cumsum(sizes)]
    # For each source vertex in block i, expected out-degree ~avg.
    src_chunks=[];dst_chunks=[]
    for i in range(num_blocks):
        for j in range(num_blocks):
            denom=sum(float(sizes[t])*(ratio if t==i else 1.) for t in range(num_blocks))
            m=int(round(float(sizes[i])*avg*float(sizes[j])*(ratio if j==i else 1.)/denom))
            if not m:continue
            src_chunks.append(rng.integers(int(starts[i]),int(starts[i+1]),size=m,dtype=np.int32))
            dst_chunks.append(rng.integers(int(starts[j]),int(starts[j+1]),size=m,dtype=np.int32))
    return _unique_edges(n,np.concatenate(src_chunks),np.concatenate(dst_chunks))


def synthetic_scaling_graph(family,n,seed,degree=8,prob_model='WC',ic_repo=None):
    rng=np.random.default_rng(seed)
    if family=='ER':src,dst=_er(n,degree,rng)
    elif family=='BA':src,dst=_ba(n,degree,rng)
    elif family=='WS':src,dst=_ws(n,degree,rng)
    elif family=='SBM':src,dst=_sbm(n,degree,rng)
    else:raise ValueError(family)
    p=add_probabilities(n,src,dst,prob_model)
    return graph_from_edges(n,src,dst,p,ic_repo=ic_repo)
