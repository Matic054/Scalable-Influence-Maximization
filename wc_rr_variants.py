# Standalone paper benchmark vendored code. PROVENANCE: RSS monitoring and RR helpers.
# Source: research branch experiment/deepim-cora-native-audit.
"""Resource-aware RR baselines for deterministic-seed IC influence maximization.

Adaptive method mirrors base_engine.imm, including its lambda formulas and
stopping logic. On a cap, it *also* returns best available sample coverage,
explicitly marked as an incomplete, heuristic RR solution. Fixed-sample RIS
is an independent alternative selection protocol, NOT official IMM.
"""
import math
import time
import gc
import threading
import os
from contextlib import contextmanager
from base_engine import RRStore, coverage_greedy, _imm_lambdas


def rss_bytes():
    # /proc is available on the target machine (Ubuntu); psutil is optional.
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss
    except ImportError:
        try:
            with open('/proc/self/statm') as f:
                return int(f.read().split()[1])*os.sysconf('SC_PAGE_SIZE')
        except OSError:
            return 0


@contextmanager
def measured_rss(interval=0.03):
    start = rss_bytes()
    state = {'start': start, 'peak': start, 'end': start}
    done = threading.Event()
    def watcher():
        while not done.wait(interval):
            b = rss_bytes()
            if b > state['peak']:
                state['peak'] = b
    thread = threading.Thread(target=watcher, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        done.set()
        thread.join(timeout=2)
        state['end'] = rss_bytes()
        state['peak'] = max(state['peak'], state['end'])


def _cap_reason(store, max_sets, max_members, deadline):
    if time.monotonic() >= deadline:
        return 'time_cap'
    if store.count >= max_sets:
        return 'rr_set_cap'
    if store.members >= max_members:
        return 'rr_member_cap'
    return 'rr_budget_exhausted'


def _snapshot(store, status, t0, requested, LB=None, history=None, detail=None):
    # Raw RR storage excludes object overhead and the auxiliary inverted index
    # allocated by the greedy coverage solver. Track RSS separately.
    return dict(status=status, seconds=time.perf_counter()-t0,
        rr_sets=store.count, rr_members=store.members,
        rr_avg_size=store.members / max(1, store.count),
        rr_raw_bytes=store.members*4+(store.count+1)*8,
        rr_target=requested, lower_bound=LB,
        stages=history or [], cap_detail=detail)


def adaptive_imm_cap(g, K, *, epsilon, ell, seed, max_rr_sets,
                     max_rr_members, timeout_seconds, cap_fallback=True):
    """Adaptive RR sampler with faithful IMM-style budget and capped fallback.

    This is the *same* algorithm as base_engine.imm when it completes, not an
    independently validated official IMM. Original theoretical guarantees are
    NOT claimed for truncated or capped runs.
    """
    if K < 1 or K >= g.n:
        raise ValueError('Require 1 <= K < n')
    start = time.perf_counter()
    deadline = time.monotonic() + timeout_seconds
    store = RRStore(g, seed)
    lp, ls = _imm_lambdas(g.n, K, epsilon, ell)
    LB=1.0
    history=[]
    status='complete'
    req=0
    max_round=max(1, int(math.log2(g.n))-1)
    for i in range(1,max_round+1):
        x=g.n/(2.0**i)
        req=math.ceil(lp/x)
        store.add(min(req, max_rr_sets), max_rr_members, deadline)
        if store.count < req:
            status=_cap_reason(store,max_rr_sets,max_rr_members,deadline)
            break
        seeds, coverage = coverage_greedy(g.n,store,K)
        frac=coverage[-1]/store.count
        history.append({'round':i, 'rr_sets':store.count,
                        'threshold_x':x, 'coverage_fraction':frac})
        if g.n*frac >= (1.+epsilon*math.sqrt(2.))*x:
            LB=g.n*frac/(1.+epsilon*math.sqrt(2.))
            break
    if status == 'complete':
        req=math.ceil(ls/LB)
        store.add(min(req,max_rr_sets),max_rr_members,deadline)
        if store.count < req:
            status=_cap_reason(store,max_rr_sets,max_rr_members,deadline)
    # Selecting on capped sketches is *always* labeled incomplete.
    if store.count and (status=='complete' or cap_fallback):
        seeds, coverage=coverage_greedy(g.n,store,K)
    else:
        seeds=[]
    if len(seeds) != len(set(seeds)):
        raise AssertionError('RR greedy returned duplicate seed nodes')
    meta=_snapshot(store,status,start,req,LB,history)
    meta['coverage_fraction']=coverage[-1]/store.count if seeds else None
    return seeds,meta


def fixed_rr(g, K, *, target_rr_sets, seed, max_rr_sets,
             max_rr_members, timeout_seconds):
    """Fixed RR-count greedy (RIS); no IMM approximation guarantee."""
    if K < 1 or K >= g.n or target_rr_sets < 1:
        raise ValueError('Require 1 <= K < n and at least one RR sample')
    start=time.perf_counter()
    deadline=time.monotonic()+timeout_seconds
    store=RRStore(g,seed)
    store.add(min(target_rr_sets,max_rr_sets),max_rr_members,deadline)
    status=('fixed_rr_complete' if store.count>=target_rr_sets else
            _cap_reason(store,max_rr_sets,max_rr_members,deadline))
    seeds,coverage=coverage_greedy(g.n,store,K) if store.count else ([],[])
    meta=_snapshot(store,status,start,target_rr_sets)
    meta['coverage_fraction']=coverage[-1]/store.count if seeds else None
    return seeds,meta
