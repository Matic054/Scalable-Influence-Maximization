# Standalone paper benchmark vendored code. PROVENANCE: IMM Tang Shi Xiao SIGMOD 2015 NumPy Numba reimplementation.
# Source: research branch experiment/deepim-cora-native-audit.
"""Adaptive IMM-style and fixed-count RR with conservative soft-memory caps.

Not an independent official IMM implementation. Full IMM-style stopping is
preserved when status == 'complete'; capped results have NO accuracy guarantee.
"""
from __future__ import annotations
import math, time, os
from array import array
import numpy as np
from numba import njit
from base_engine import RRStore, _imm_lambdas
from fast_selections import rr_coverage_fast as coverage_greedy
from wc_rr_variants import rss_bytes
from common import stable_seed

@njit(cache=True)
def _rr_single_profile(n,ptr,src,prob,seen,queue,stamp):
    # Semantically identical to base_engine._rr_single with stop_seed=None.
    # Counts actual examined incoming arcs (not merely live edges).
    root=np.random.randint(0,n)
    seen[root]=stamp; queue[0]=root
    head=0;tail=1;edge_tests=0;arc_scans=0
    while head<tail:
        v=queue[head];head+=1
        for pos in range(ptr[v],ptr[v+1]):
            arc_scans+=1
            u=src[pos]
            if seen[u]!=stamp:
                edge_tests+=1
                if np.random.random()<prob[pos]:
                    seen[u]=stamp;queue[tail]=u;tail+=1
    return tail,edge_tests,arc_scans

class ProfiledRRStore(RRStore):
    def __init__(self,g,seed):
        super().__init__(g,seed)
        self.edge_tests=0
        self.arc_scans=0
    def add(self,target,max_members,deadline=None):
        before=self.count
        while self.count<target:
            if self.members>=max_members or (deadline is not None and time.monotonic()>deadline):
                break
            ln,tests,scans=_rr_single_profile(self.g.n,self.g.in_ptr,self.g.in_src,
                        self.g.in_prob,self.seen,self.queue,self.count+1)
            self.edge_tests+=tests
            self.arc_scans+=scans
            self.flat.frombytes(self.queue[:ln].tobytes())
            self.ptr.append(len(self.flat))
        return self.count-before


def _memory_members_limit(n, requested_members, max_rss_bytes):
    """Reserve memory for constructing the RR inverted index and JIT overhead.

    Peak coverage storage can exceed RR flat storage: the inverted index alone
    requires another 4 bytes per RR membership, plus counts and temporary arrays.
    Use 24 bytes/membership against remaining memory to be deliberately cautious.
    This is a soft cap backed by the independent parent's RSS watchdog.
    """
    if not max_rss_bytes:
        return int(requested_members)
    start=rss_bytes()
    reserve=max(256*1024**2, 64*n)
    remaining=max(0,int(max_rss_bytes)-start-reserve)
    return max(0,min(int(requested_members), remaining//24))


def _add(store,target,limit_sets,limit_members,deadline,max_rss_bytes):
    """Check memory after bounded RR batches; stops before greedy indexing."""
    while store.count<target:
        if time.monotonic()>=deadline:return 'time_cap'
        if store.count>=limit_sets:return 'rr_set_cap'
        if store.members>=limit_members:return 'rr_member_cap'
        if max_rss_bytes and rss_bytes()>0.81*max_rss_bytes:
            return 'rss_guard_cap'
        end=min(target,limit_sets,store.count+256)
        prev=store.count
        store.add(end,limit_members,deadline)
        if store.count==prev:return 'rr_member_cap' if store.members>=limit_members else 'time_cap'
    return 'complete'


def _finish(store,K,t0,status,requested,history,LB,max_rss_bytes):
    # If any RR sets exist, always give a best-effort seed set from this sketch.
    # The parent RSS monitor independently enforces a hard per-method limit.
    tcover=time.perf_counter()
    if store.count:
        seeds,coverage=coverage_greedy(store.g.n,store,K)
        cover=float(coverage[-1]/store.count)
    else:
        seeds=[];cover=None
    return seeds, dict(status=status, seconds=time.perf_counter()-t0,
        coverage_seconds=time.perf_counter()-tcover,
        rr_sets=store.count, rr_members=store.members, rr_edge_tests=store.edge_tests, rr_arc_scans=store.arc_scans,
        rr_avg_size=store.members/max(1,store.count),
        rr_raw_bytes=store.members*4+(store.count+1)*8,
        rr_target=requested, lower_bound=LB, coverage_fraction=cover,
        stages=history, rss_guard_bytes=max_rss_bytes)


def adaptive_rr(g,K,epsilon,ell,seed,max_rr_sets,max_rr_members,
                timeout_seconds,max_rss_bytes,independent_final=True):
    """IMM-style adaptive LB, followed by an INDEPENDENT final RR collection.

    The original IMM implementation reuses exploration samples for the final
    greedy selection. Its data-dependent stopping time can bias that sample.
    Chen (2018, arXiv:1808.09363) identifies the associated proof gap.
    When independent_final=True the exploration samples determine only LB
    and final target; a fresh independently seeded RR collection determines
    the selected vertices. The time and memory limits count BOTH phases.

    Status='complete' requires every final sample to have been generated.
    Capped output is only best effort, NOT approximation-certified.
    """
    t0=time.perf_counter()
    deadline=time.monotonic()+timeout_seconds
    explorer=ProfiledRRStore(g,stable_seed(seed,"imm_exploration") if independent_final else seed)
    limited=_memory_members_limit(g.n,max_rr_members,max_rss_bytes)
    lprime,lstar=_imm_lambdas(g.n,K,epsilon,ell)
    LB=1.0;hist=[];requested=0;status='complete'
    for i in range(1,max(1,int(math.log2(g.n))-1)+1):
        x=g.n/(2.0**i)
        requested=math.ceil(lprime/x)
        status=_add(explorer,requested,max_rr_sets,limited,deadline,max_rss_bytes)
        if status!='complete':break
        seeds,cover=coverage_greedy(g.n,explorer,K)
        frac=float(cover[-1]/explorer.count)
        hist.append({'round':i,'rr_sets':explorer.count,
                     'target_x':x,'coverage':frac})
        if g.n*frac>=(1+epsilon*math.sqrt(2))*x:
            LB=g.n*frac/(1+epsilon*math.sqrt(2))
            break

    exploration=dict(rr_sets=explorer.count,rr_members=explorer.members,
        edge_tests=explorer.edge_tests,arc_scans=explorer.arc_scans)
    exploration_seconds=time.perf_counter()-t0
    final_seed=(stable_seed(seed,"imm_final_independent") if independent_final else seed)
    used_fallback=False
    final_store=explorer
    if status=='complete':
        requested=math.ceil(lstar/LB)
        if independent_final:
            # A distinct Numba RNG stream and a distinct collection. Do NOT
            # combine these samples with LB-stage RR sets during greedy.
            final_store=ProfiledRRStore(g,final_seed)
            # Count all RR sets and memberships toward the common budget.
            sets_left=max(0,int(max_rr_sets)-explorer.count)
            members_left=max(0,int(limited)-explorer.members)
            status=_add(final_store,requested,sets_left,members_left,
                        deadline,max_rss_bytes)
            if final_store.count==0:
                # Preserve a diagnostic K-set from exploration if hard caps
                # preclude even a single final sample; NEVER call it complete.
                final_store=explorer
                used_fallback=True
                if status=='complete':status='rr_set_cap'
        else:
            status=_add(final_store,requested,max_rr_sets,limited,
                        deadline,max_rss_bytes)
    else:
        used_fallback=independent_final

    seeds,meta=_finish(final_store,K,t0,status,requested,hist,LB,max_rss_bytes)
    meta.update(imm_sampling=('independent_final' if independent_final
                              else 'original_reuse'),
                final_seed=final_seed if independent_final else None,
                exploration=exploration,
                exploration_seconds=exploration_seconds,
                final_rr_sets=(0 if used_fallback and independent_final
                               else final_store.count),
                final_rr_members=(0 if used_fallback and independent_final
                                  else final_store.members),
                total_rr_sets_generated=(exploration['rr_sets']
                     + (0 if final_store is explorer else final_store.count)
                     if independent_final else final_store.count),
                total_rr_members_generated=(exploration['rr_members']
                     + (0 if final_store is explorer else final_store.members)
                     if independent_final else final_store.members),
                used_exploration_fallback=used_fallback,
                corrected_independent_final=bool(independent_final))
    return seeds,meta

def fixed_rr(g,K,target_rr_sets,seed,max_rr_sets,max_rr_members,timeout_seconds,max_rss_bytes):
    t0=time.perf_counter();deadline=time.monotonic()+timeout_seconds
    store=ProfiledRRStore(g,seed)
    limited=_memory_members_limit(g.n,max_rr_members,max_rss_bytes)
    status=_add(store,target_rr_sets,max_rr_sets,limited,deadline,max_rss_bytes)
    if status=='complete':status='fixed_rr_complete'
    return _finish(store,K,t0,status,target_rr_sets,[],None,max_rss_bytes)
