# Standalone paper benchmark vendored code. PROVENANCE: SKIM Cohen Delling Pajor Werneck CIKM 2014 Numba port.
# Source: research branch experiment/deepim-cora-native-audit.
"""SKIM (Cohen, Delling, Pajor, Werneck, CIKM 2014), Numba port.

Derived from original SKIM C++ code: Copyright (c) Microsoft Corporation.
MIT license; see THIRD_PARTY_SKIM_LICENSE.txt.

Direct algorithmic translation of Luftschlange/ms-skim/src/SKIM.h:
  rank-ordered vertex/instance pairs; incremental reverse-live BFS;
  stop as soon as a sketch reaches k; inverted per-pair sketch lists;
  forward residual BFS after selection; bucket selection after ranks exhaust.

All inner loops are Numba nopython code. Uses common PreparedGraph CSR and
heterogeneous probability arrays (quantized to C++'s 3,000,000 ticks).
The C++-style Murmur hash is keyed by (source,target,instance,l,randomSeed).
There is no Python callback and no pre-materialization of live-edge graphs.
"""
import time
import numpy as np
from numba import njit

RESOLUTION=3000000

@njit(cache=True)
def _rotl32(v,r):
    return np.uint32((v << np.uint32(r)) | (v >> np.uint32(32-r)))

@njit(cache=True)
def murmur3_hash(u,v,instance,ell,seed):
    """Exact sequence of uint32 operations in original SKIM::Murmur3Hash."""
    c1=np.uint32(0xcc9e2d51); c2=np.uint32(0x1b873593)
    h=np.uint32((np.uint32(seed)<<np.uint32(16))+np.uint32(ell))
    z=np.uint32(np.uint32(u)*c1); z=_rotl32(z,15); z=np.uint32(z*c2)
    h=np.uint32(h^z); h=_rotl32(h,13); h=np.uint32(h*np.uint32(5)+np.uint32(0xe6546b64))
    z=np.uint32(np.uint32(v)*c1); z=_rotl32(z,15); z=np.uint32(z*c2)
    h=np.uint32(h^z); h=_rotl32(h,13); h=np.uint32(h*np.uint32(5)+np.uint32(0xe6546b64))
    z=np.uint32(np.uint32(instance)*c1); z=_rotl32(z,15); z=np.uint32(z*c2)
    h=np.uint32(h^z)
    h=np.uint32(h^np.uint32(10))
    h=np.uint32(h^(h>>np.uint32(16)));h=np.uint32(h*np.uint32(0x85ebca6b))
    h=np.uint32(h^(h>>np.uint32(13)));h=np.uint32(h*np.uint32(0xc2b2ae35))
    h=np.uint32(h^(h>>np.uint32(16)))
    return h

@njit(cache=True)
def _live(u,v,instance,ell,seed,threshold):
    return murmur3_hash(u,v,instance,ell,seed)%np.uint32(RESOLUTION) < threshold

@njit(cache=True)
def _bucket_add(u,s,heads,following,previous):
    old=heads[s]
    heads[s]=u
    previous[u]=-1
    following[u]=old
    if old>=0:previous[old]=u

@njit(cache=True)
def _bucket_remove(u,s,heads,following,previous):
    p=previous[u];q=following[u]
    if p<0:heads[s]=q
    else:following[p]=q
    if q>=0:previous[q]=p
    previous[u]=-1;following[u]=-1

@njit(cache=True)
def _skim_core(n,in_ptr,in_src,in_threshold,out_ptr,dst,out_threshold,
               budget,ksize,ell,seed):
    # int32 per (instance,vertex), as in C++ uint16/uint32 counters (int32 is safe).
    # Use flat arrays to replace std::unordered_map<pair, vector<vertex>>.
    if n*ell>2147483647:raise ValueError('n*ell exceeds 32-bit index range')
    pair_count=n*ell
    covered=np.zeros(pair_count,np.uint8)
    processed=np.zeros(pair_count,np.uint8)
    index_head=np.full(pair_count,-1,np.int32)
    sketch_size=np.zeros(n,np.int32)
    picked=np.zeros(n,np.uint8)
    # Inverted linked list nodes allocated/recycled in contiguous arrays.
    capacity=max(4096,min(n*max(1,ksize),262144))
    inv_node=np.empty(capacity,np.int32)
    inv_next=np.empty(capacity,np.int32)
    used=0;free_head=-1;peak_links=0;active_links=0
    queue=np.empty(n,np.int32)
    seen=np.zeros(n,np.int32)
    stamp=0
    ranks=np.arange(n,dtype=np.int32)
    rank=0; numperm=0
    permthresh=ell-(ell//10+1)
    exhausted=False
    bucket_heads=np.full(ksize+1,-1,np.int32)
    bucket_next=np.full(n,-1,np.int32)
    bucket_prev=np.full(n,-1,np.int32)
    top_bucket=0
    chosen=np.empty(budget,np.int32)
    estimated=np.zeros(budget,np.float64)
    rank_at_pick=np.zeros(budget,np.int64)
    covered_by_pick=np.zeros(budget,np.int64)
    inv_inserts=0;rev_edge_tests=0;fwd_edge_tests=0;rank_pairs=0
    num_selected=0;coverage_sum=0
    np.random.seed(seed&0x7fffffff)

    while num_selected<budget:
        winner=-1
        # Rank-ordered truncated reverse BFS until somebody reaches k.
        if not exhausted:
            while rank<pair_count and winner<0:
                vi=rank%n
                if vi==0:
                    np.random.shuffle(ranks)
                    numperm+=1
                u=int(ranks[vi])
                # Match C++: choose an unprocessed instance uniformly.
                if numperm<permthresh:
                    instance=np.random.randint(0,ell)
                    while processed[instance*n+u]:instance=np.random.randint(0,ell)
                else:
                    remaining=ell-numperm+1
                    pos=np.random.randint(0,remaining)
                    instance=0
                    for j in range(ell):
                        if not processed[j*n+u]:
                            if pos==0:
                                instance=j
                                break
                            pos-=1
                pid=instance*n+u
                processed[pid]=1
                rank+=1;rank_pairs+=1
                if covered[pid]:continue
                stamp+=1
                seen[u]=stamp
                queue[0]=u
                head=0;tail=1
                while head<tail:
                    v=int(queue[head]);head+=1
                    sketch_size[v]+=1
                    # index[instance*n+u] <- v : push linked inverted index.
                    if free_head>=0:
                        node=free_head;free_head=inv_next[node]
                    else:
                        if used==len(inv_node):
                            cap2=2*len(inv_node)
                            buf=np.empty(cap2,np.int32); buf[:used]=inv_node[:used];inv_node=buf
                            buf=np.empty(cap2,np.int32); buf[:used]=inv_next[:used];inv_next=buf
                        node=used;used+=1
                    inv_node[node]=v
                    inv_next[node]=index_head[pid]
                    index_head[pid]=node
                    active_links+=1; inv_inserts+=1
                    if active_links>peak_links:peak_links=active_links
                    if sketch_size[v]>=ksize:
                        winner=v
                        estimated[num_selected]=(ksize-1)*n/rank
                        break
                    for a in range(in_ptr[v],in_ptr[v+1]):
                        w=int(in_src[a])
                        if covered[instance*n+w] or seen[w]==stamp:continue
                        rev_edge_tests+=1
                        if _live(w,v,instance,ell,seed,in_threshold[a]):
                            seen[w]=stamp
                            queue[tail]=w;tail+=1
            if winner<0:
                exhausted=True
                for v in range(n):
                    z=sketch_size[v]
                    if z>0 and not picked[v]:
                        _bucket_add(v,z,bucket_heads,bucket_next,bucket_prev)
                        if z>top_bucket:top_bucket=z
        if exhausted and winner<0:
            while top_bucket>0 and bucket_heads[top_bucket]<0:
                top_bucket-=1
            if top_bucket==0:break
            winner=bucket_heads[top_bucket]
            estimated[num_selected]=float(sketch_size[winner])/ell
            # Remove so future bucket updates never touch a selected vertex.
            _bucket_remove(winner,sketch_size[winner],bucket_heads,bucket_next,bucket_prev)

        picked[winner]=1
        chosen[num_selected]=winner
        rank_at_pick[num_selected]=rank
        newly_covered=0
        # Forward BFS on each of ell live-edge instances, as in C++.
        for instance in range(ell):
            if covered[instance*n+winner]:continue
            stamp+=1
            seen[winner]=stamp
            queue[0]=winner
            head=0;tail=1
            while head<tail:
                u=int(queue[head]);head+=1
                pid=instance*n+u
                if covered[pid]:continue
                covered[pid]=1
                newly_covered+=1
                # Remove (u,instance) from ALL sketches containing the pair.
                link=index_head[pid]
                while link>=0:
                    v=inv_node[link]
                    old=sketch_size[v]
                    sketch_size[v]=old-1
                    if exhausted and not picked[v]:
                        _bucket_remove(v,old,bucket_heads,bucket_next,bucket_prev)
                        if old>1:_bucket_add(v,old-1,bucket_heads,bucket_next,bucket_prev)
                    nxt=inv_next[link]
                    inv_next[link]=free_head
                    free_head=link
                    link=nxt
                    active_links-=1
                index_head[pid]=-1
                for a in range(out_ptr[u],out_ptr[u+1]):
                    v=int(dst[a])
                    if covered[instance*n+v] or seen[v]==stamp:continue
                    fwd_edge_tests+=1
                    if _live(u,v,instance,ell,seed,out_threshold[a]):
                        seen[v]=stamp
                        queue[tail]=v;tail+=1
        coverage_sum+=newly_covered
        covered_by_pick[num_selected]=coverage_sum
        num_selected+=1
    # C++ stops early at saturation: provide deterministic extension for
    # benchmark K-set requirement, while exposing early exhaustion explicitly.
    nonzero_picks=num_selected
    if num_selected<budget:
        for u in range(n):
            if not picked[u]:
                chosen[num_selected]=u
                estimated[num_selected]=0.
                rank_at_pick[num_selected]=rank
                covered_by_pick[num_selected]=coverage_sum
                num_selected+=1
                if num_selected==budget:break
    return chosen,estimated,rank_at_pick,covered_by_pick,(rank,rev_edge_tests,fwd_edge_tests,
           inv_inserts,peak_links,nonzero_picks,used)


def skim(g,K,sketch_size=64,instances=64,seed=123):
    """Run C++-faithful SKIM against PreparedGraph; returns ordered seeds/meta.

    The returned list can be sliced to smaller seed budgets, but time-to-prefix
    requires instrumented timings (full-run time alone is not a prefix time).
    """
    if not 1<=K<=g.n:raise ValueError('K must be in [1,n]')
    if not 2<=sketch_size<=32767 or not 1<=instances<=65535:
        raise ValueError('invalid sketch_size or instances')
    if int(g.n)*int(instances)>=2**31:raise ValueError('n*instances too large')
    t0=time.perf_counter()
    # Explicit quantization implements native C++ resolution consistently.
    inp=np.minimum(RESOLUTION,np.maximum(0,np.floor(g.in_prob*RESOLUTION))).astype(np.uint32)
    out=np.minimum(RESOLUTION,np.maximum(0,np.floor(g.prob*RESOLUTION))).astype(np.uint32)
    output=_skim_core(g.n,g.in_ptr,g.in_src,inp,g.out_ptr,g.dst,out,
                      int(K),int(sketch_size),int(instances),int(seed))
    nodes,estimated,ranks,coverage,stats=output
    meta={'status':'complete','sketch_k':int(sketch_size),'instances':int(instances),
          'edge_probability_resolution':RESOLUTION,'rank_pairs_processed':int(stats[0]),
          'reverse_live_edge_tests':int(stats[1]),'forward_live_edge_tests':int(stats[2]),
          'inverted_index_insertions':int(stats[3]),'peak_inverted_entries':int(stats[4]),
          'max_inverted_slots_allocated':int(stats[6]),'true_skim_picks':int(stats[5]),
          'saturated_before_budget':bool(stats[5]<K),
          'cumulative_sampled_coverage':int(coverage[min(K-1,len(coverage)-1)]),
          'rank_at_final_pick':int(ranks[-1]),
          'mean_estimated_marginal':float(estimated.mean()),
          'selection_seconds_internal':time.perf_counter()-t0}
    return nodes.tolist(),meta
