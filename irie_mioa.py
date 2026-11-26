# Standalone paper benchmark vendored code. PROVENANCE: IRIE Jung Heo Chen ICDM 2012.
# Source: research branch experiment/deepim-cora-native-audit.
"""IRIE (Jung, Heo, Chen, ICDM 2012), directed independent cascade.

Original paper's IC configuration:
  alpha=0.7, MIOA threshold=1/320, rank tolerance=1e-4,
  first ranking solve <=20 iterations and later warm-start solves <=5.
IE uses SUM of per-seed maximum-probability MIOA activations, NOT MIIA or
noisy-OR. Values above one are clipped to [0,1] for valid residual weights.
MIOA is computed incrementally after selecting each seed.

See https://arxiv.org/abs/1111.4795, Sec 3.2 and Sec 4.1.
"""
import heapq
import math
import time
import os
import json
from pathlib import Path

import numpy as np
from numba import njit


@njit(cache=True)
def _ir_iteration(n, src, dst, prob, residual, old, alpha):
    nxt = residual.copy()
    # r[u]=(1-AP[u])*(1+alpha*sum_{v:u->v}p_uv*r[v])
    for e in range(len(src)):
        u = src[e]
        nxt[u] += residual[u] * alpha * prob[e] * old[dst[e]]
    return nxt


def _mioa_add(g, root, influence_sum, threshold):
    """Add AP_root(v) estimated by its maximum-probability directed path.

    The maximum path-product tree is obtained by forward Dijkstra with
    edge length -log(p). A node's contribution is exp(-distance).
    Stop at the original paper's probability threshold.
    """
    cap = -math.log(threshold)
    best = {int(root): 0.0}
    heap = [(0.0, int(root))]
    settled = 0
    examined = 0
    while heap:
        dist, u = heapq.heappop(heap)
        if dist > best[u] + 1e-12:
            continue
        if dist > cap + 1e-12:
            break
        influence_sum[u] += math.exp(-dist)
        settled += 1
        for e in range(int(g.out_ptr[u]), int(g.out_ptr[u+1])):
            p = float(g.prob[e])
            if p <= 0.0:
                continue
            examined += 1
            v = int(g.dst[e])
            nd = dist - math.log(p)
            if nd <= cap and nd < best.get(v, float('inf')) - 1e-12:
                best[v] = nd
                heapq.heappush(heap, (nd, np.int64(v)))
    return settled, examined



@njit(cache=True)
def _mioa_add_jit(out_ptr, dst, prob, root, influence_sum, threshold,
                  best, stamps, stamp):
    """Compiled same Dijkstra as _mioa_add (Jung et al. 2012, MIOA).

    A stamped dense distance array replaces Python's sparse dictionary.
    Stamps permit reuse across K seeds without an O(n) clear per seed.
    heapq operates on Numba's typed list of (float64 distance,int64 vertex)
    tuples. Preserve the reference's 1e-12 stale/tie guards and edge-order.
    """
    cap = -math.log(threshold)
    stamps[root] = stamp
    best[root] = 0.0
    heap = [(0.0, int(root))]
    settled = 0
    examined = 0
    while len(heap):
        dist, u = heapq.heappop(heap)
        if dist > best[u] + 1e-12:
            continue
        if dist > cap + 1e-12:
            break
        influence_sum[u] += math.exp(-dist)
        settled += 1
        for e in range(out_ptr[u], out_ptr[u+1]):
            p = prob[e]
            if p <= 0.0:
                continue
            examined += 1
            v = int(dst[e])
            nd = dist - math.log(p)
            previous = best[v] if stamps[v] == stamp else math.inf
            if nd <= cap and nd < previous - 1e-12:
                stamps[v] = stamp
                best[v] = nd
                heapq.heappush(heap, (nd, np.int64(v)))
    return settled, examined

def irie(g, K, alpha=0.7, theta=1/320, tolerance=1e-4,
         initial_iterations=20, subsequent_iterations=5, checkpoint_path=None,
         mioa_backend='python'):
    """Return (K distinct nodes, metadata); selection time measured by worker."""
    if not 1 <= K <= g.n:
        raise ValueError('invalid K')
    if not (0 < theta <= 1) or not (0 <= alpha <= 1):
        raise ValueError('invalid IRIE parameters')
    if mioa_backend not in ('python', 'numba'):
        raise ValueError('mioa_backend must be python or numba')
    t0 = time.perf_counter()
    checkpoint_io_seconds = 0.0
    best = np.empty(g.n, dtype=np.float64) if mioa_backend == 'numba' else None
    stamps = np.zeros(g.n, dtype=np.int64) if mioa_backend == 'numba' else None
    ap_sum = np.zeros(g.n, dtype=np.float64)
    chosen = np.zeros(g.n, dtype=np.bool_)
    ranking = np.ones(g.n, dtype=np.float64)
    seeds = []
    rank_iterations = []
    mioa_visited = mioa_edges = 0
    for step in range(K):
        ap = np.minimum(1.0, ap_sum)
        ap[chosen] = 1.0
        residual = 1.0 - ap
        limit = initial_iterations if step == 0 else subsequent_iterations
        for it in range(limit):
            nxt = _ir_iteration(
                g.n, g.src, g.dst, g.prob, residual, ranking, alpha
            )
            change = np.max(np.abs(nxt-ranking))
            ranking = nxt
            if change < tolerance:
                break
        rank_iterations.append(it+1)
        scores = ranking.copy()
        scores[chosen] = -np.inf
        u = int(np.argmax(scores))
        chosen[u] = True
        seeds.append(u)
        if mioa_backend == 'numba':
            visited, edges = _mioa_add_jit(g.out_ptr, g.dst, g.prob, u,
                                          ap_sum, theta, best, stamps, step+1)
        else:
            visited, edges = _mioa_add(g, u, ap_sum, theta)
        mioa_visited += visited
        mioa_edges += edges
        checkpoint_stride=max(5,min(50,K//25))
        if (checkpoint_path is not None and
            (len(seeds)<=20 or len(seeds)%checkpoint_stride==0 or len(seeds)==K)):
            # Prefixes are independent of the ultimate requested K, unlike
            # DMP/IPL's K-dependent batching cap. Checkpoint after every
            # completed seed so a parent-enforced timeout preserves work.
            checkpoint_start=time.perf_counter()
            target=Path(checkpoint_path)
            target.parent.mkdir(parents=True,exist_ok=True)
            # Checkpointing is experimental fault-tolerance I/O, not part of
            # IRIE's influence ranking or MIOA selection. The stored elapsed
            # time excludes previous checkpoint I/O and this write itself.
            obj=dict(K_requested=K,seeds=seeds.copy(),K_completed=len(seeds),
                     selection_seconds=checkpoint_start-t0-checkpoint_io_seconds,
                     rank_iterations_total=sum(rank_iterations))
            tmp=target.with_suffix(".tmp")
            tmp.write_text(json.dumps(obj))
            os.replace(tmp,target)
            checkpoint_io_seconds += time.perf_counter()-checkpoint_start
    return seeds, dict(status='complete', alpha=alpha, mioa_theta=theta,
                      mioa_backend=mioa_backend,
                      rank_iterations=rank_iterations,
                      rank_iterations_total=sum(rank_iterations),
                      mioa_visited_total=mioa_visited,
                      mioa_edges_examined=mioa_edges,
                      seconds_internal=time.perf_counter()-t0-checkpoint_io_seconds,
                      checkpoint_io_seconds=checkpoint_io_seconds)
