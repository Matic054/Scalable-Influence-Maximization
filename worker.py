#!/usr/bin/env python3
"""Single selection worker: one method, one immutable graph, one K, one repetition.

Called in a separate process by benchmark.py, with explicit RSS and wall-time
limits imposed by the parent. Numba JIT is warmed *before* selection timing.
Native author C++ graph-formatting is recorded separately from selection time.
"""
from __future__ import annotations
import argparse,json,os,time,traceback
from pathlib import Path
import numpy as np
from base_datasets import graph_from_edges
from base_engine import prepare_graph,_dmp_gradient_core
from graph_prep import load_prepared,sha256
from optimized_dmp import gradient as dmp_gradient
from optimization_methods import choose_kernel
from fast_selections import (fast_batched,fast_coverage_greedy,
                             weighted_degree_discount,_rr_segment_coverage)
from ipl_im import ipl_core
from ale_im import ale_im
from scale_rr import adaptive_rr,fixed_rr
from skim_numba import skim
from irie_mioa import irie
from native_opim import run_native,prepare_native_graph


def run_method(g,method,K,seed,graph_path,opts):
    """Parse explicit method names; no implicit tuning from results."""
    t0=time.perf_counter()
    if method.startswith("DMP_T") and method.endswith("_sequential"):
        # True one-seed-per-gradient ablation of the paper's batch controller.
        # fixed batch=1 removes all within-batch stale-gradient effects.
        T=int(method.removeprefix("DMP_T").removesuffix("_sequential"))
        nodes,_,metadata=fast_batched(g,K,T,choose_kernel(g,"optimized"),
              scheme="fixed",batch=1,corrected=False)
        metadata.update(T=T,effective_tree_horizon=T+1,
                        ablation="one_gradient_per_seed")
    elif method.startswith("IPL_T") and method.endswith("_sequential"):
        T=int(method.removeprefix("IPL_T").removesuffix("_sequential"))
        nodes,_,metadata=fast_batched(g,K,T,ipl_core,scheme="fixed",batch=1,corrected=False)
        metadata.update(T=T,ablation="one_gradient_per_seed")
    elif method.startswith("DMP_T"):
        ordinary=method.endswith("_ordinary")
        base=method.removesuffix("_ordinary") if ordinary else method
        t,d=base.removeprefix("DMP_T").split("_propc")
        T=int(t);denom=int(d)
        if T<0 or denom<=0:raise ValueError(method)
        nodes,_,metadata=fast_batched(g,K,T,choose_kernel(g,"optimized"),
              scheme="double",cap=max(2,(K+denom-1)//denom),
              corrected=not ordinary)
        metadata["T"]=T;metadata["effective_tree_horizon"]=T+1
    elif method.startswith("IPL_T"):
        ordinary=method.endswith("_ordinary")
        base=method.removesuffix("_ordinary") if ordinary else method
        t,d=base.removeprefix("IPL_T").split("_propc")
        T=int(t);denom=int(d)
        if T<1 or denom<=0:raise ValueError(method)
        nodes,_,metadata=fast_batched(g,K,T,ipl_core,
              scheme="double",cap=max(2,(K+denom-1)//denom),
              corrected=not ordinary)
        metadata["T"]=T
    elif method.startswith("ALE_T"):
        nodes,metadata=ale_im(g,K,T=int(method.removeprefix("ALE_T")))
    elif method=="weighted_degree":
        # ALE_T1 and weighted out-degree are mathematically identical rankings.
        out=np.bincount(g.src,weights=g.prob,minlength=g.n)
        nodes=np.argsort(-out,kind="stable")[:K].astype(np.int32).tolist()
        metadata=dict(equivalent_to="ALE_T1")
    elif method=="weighted_degree_discount":
        nodes,metadata=weighted_degree_discount(g,K)
    elif method=="one_round_coverage":
        nodes,_=fast_coverage_greedy(g,K)
        metadata=dict(objective="exact_noisy_or_one_step_IC")
    elif method=="IRIE_MIOA":
        nodes,metadata=irie(g,K,checkpoint_path=opts.progress,
                            mioa_backend="numba")
    elif method.startswith("SKIM_l"):
        ell,kk=method.removeprefix("SKIM_l").split("_k")
        nodes,metadata=skim(g,K,sketch_size=int(kk),instances=int(ell),seed=seed)
    elif method.startswith("IMM_e"):
        nodes,metadata=adaptive_rr(g,K,float(method.split("_e")[1]),
                 1.,seed,int(opts.max_rr_sets),int(opts.max_rr_members),
                 float(opts.rr_timeout),float(opts.rss_bytes),
                 independent_final=True)
    elif method.startswith(("OPIMC_vanilla_e","SUBSIM_native_e")):
        nodes,metadata=run_native(g,graph_path,method,K,binary=opts.native_binary,
                                  timeout=float(opts.native_timeout),seed=seed)
    elif method=="random":
        nodes=np.random.default_rng(seed).choice(g.n,K,replace=False).tolist()
        metadata=dict(seed=seed)
    else:raise ValueError("Unsupported method: "+str(method))
    secs=time.perf_counter()-t0
    if method=="IRIE_MIOA":
        # IRIE's fault-tolerance checkpoints perform filesystem I/O during
        # selection. Exclude that experiment-specific overhead, and retain
        # the encompassing call time for diagnostics.
        metadata["selection_wrapper_seconds"]=secs
        secs=float(metadata["seconds_internal"])
        if not np.isfinite(secs) or secs<0:
            raise ValueError("Invalid checkpoint-adjusted IRIE selection timer")
        metadata["selection_timing_source"]="irie_internal_excluding_checkpoint_io"
    elif method.startswith(("OPIMC_vanilla_e","SUBSIM_native_e")):
        # The authors' algorithm timer excludes graph parsing (correct) but
        # also excludes their Alg constructor, which initializes RR indexing
        # and scans all arcs (algorithm-specific, so it MUST be included).
        # Our verified, RNG-seed/instrumentation-only native patch reports
        # that setup separately. Neither native subprocess startup nor
        # common graph loading belongs to published selection time.
        native_seconds=float(metadata["native_reported_seconds"])+float(
            metadata["native_algorithm_initialization_seconds"])
        if not np.isfinite(native_seconds) or native_seconds<0:
            raise ValueError("Invalid native internal selection timer")
        metadata["native_wrapper_wall_seconds"]=secs
        metadata["selection_timing_source"]="authors_internal_alg_cpp_plus_initialization"
        secs=native_seconds
    else:
        metadata["selection_timing_source"]="python_perf_counter_after_warmup"
    if method.startswith(("OPIMC_vanilla_e","SUBSIM_native_e")):
        metadata["native_binary_sha256"]=sha256(opts.native_binary)
        # native_opim verifies source commit when a .git checkout exists.
        # Do not overwrite its value with an unchecked hard-coded revision.
    status=metadata.get("status","complete")
    # A capped IMM run might produce a best-effort valid set, but the
    # resulting seed set is NOT certified. Preserve original status.
    if len(nodes)!=K or len(set(nodes))!=K or not all(0<=int(u)<g.n for u in nodes):
        raise ValueError("Algorithm returned invalid K-element seed set")
    return dict(status=status,method=method,K=K,method_seed=seed,
        selection_seconds=secs,seed_set=list(map(int,nodes)),metadata=metadata)


def warmup(g,method,K,seed,graph_path,opts):
    """JIT kernels are compiled on a micrograph, not on the benchmark graph."""
    s=np.array([0,0,1,2,3,4],np.int32)
    d=np.array([1,2,2,3,4,0],np.int32)
    small=prepare_graph(graph_from_edges(5,s,d,np.full(len(s),.15)))
    if method.startswith("DMP_T"):
        T=int(method.removeprefix("DMP_T").split("_")[0])
        fast_batched(small,2,T,choose_kernel(small,"optimized"),scheme="double",cap=2)
        # On WC graphs p=1 may require the zero-aware DMP kernel.
        # Compiling only the no-zero kernel would charge its compilation to
        # the first real timed selection with a different probability regime.
        fast_batched(small,2,T,_dmp_gradient_core,scheme="double",cap=2)
    elif method.startswith("IPL_T"):
        T=int(method.removeprefix("IPL_T").split("_")[0])
        fast_batched(small,2,T,ipl_core,scheme="double",cap=2)
    elif method.startswith("ALE_T"):
        ale_im(small,2,int(method.removeprefix("ALE_T")))
    elif method=="weighted_degree_discount":
        weighted_degree_discount(small,2)
    elif method=="one_round_coverage":
        fast_coverage_greedy(small,2)
    elif method=="IRIE_MIOA":
        irie(small,2,mioa_backend="numba")
    elif method.startswith("SKIM_l"):
        skim(small,2,sketch_size=4,instances=4,seed=17)
    elif method.startswith("IMM_e"):
        # Exercise RR generation AND the greedy kernel used by corrected IMM.
        fixed_rr(small,2,12,seed,1000,1000,10.,0)
        # Large-K RR greedy uses an entirely different Numba coverage kernel
        # than the K<=64 reference. Warm its exact int32/int64 signature.
        _rr_segment_coverage(small.n,
            np.array([0,1,2,0,3],np.int32),
            np.array([0,2,3,5],np.int64),2)
        adaptive_rr(small,2,.5,1.,seed,300,3000,10.,0,
                    independent_final=True)
    elif method.startswith(("OPIMC_vanilla_e","SUBSIM_native_e")):
        prepare_native_graph(g,graph_path,opts.native_binary,
                             timeout=min(500.,opts.native_timeout))


def main():
    p=argparse.ArgumentParser()
    for name in ("graph","method","output","progress","native-binary"):
        p.add_argument("--"+name,required=name in ("graph","method","output"))
    p.add_argument("--K",type=int,required=True)
    p.add_argument("--seed",type=int,default=123)
    p.add_argument("--max-rr-sets",type=int,default=8_000_000)
    p.add_argument("--max-rr-members",type=int,default=80_000_000)
    p.add_argument("--rss-bytes",type=int,default=10*1024**3)
    p.add_argument("--rr-timeout",type=float,default=1750)
    p.add_argument("--native-timeout",type=float,default=1750)
    a=p.parse_args()
    if a.native_binary is None:a.native_binary="third_party/subsim/subsim"
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    try:
        g=load_prepared(a.graph)
        if not 1<=a.K<=g.n:raise ValueError("Invalid K")
        w=time.perf_counter()
        warmup(g,a.method,a.K,a.seed,a.graph,a)
        warmup_s=time.perf_counter()-w
        result=run_method(g,a.method,a.K,a.seed,a.graph,a)
        result.update(warmup_seconds=warmup_s,
            worker_total_seconds=time.perf_counter()-start)
        out=target.with_suffix(".tmp")
        out.write_text(json.dumps(result,indent=2,allow_nan=False))
        os.replace(out,target)
    except Exception:
        err=target.with_suffix(".error.txt")
        err.write_text(traceback.format_exc())
        raise

if __name__=="__main__":main()
