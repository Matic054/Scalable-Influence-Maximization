"""Independent common-random-numbers (CRN) IC evaluation, resumable batches.

For a fixed trial index, every candidate seed set is evaluated on exactly
the same conceptual live-edge graph, even though the graph is never explicitly
materialized. The random bit for directed edge e is a counter-based hash of
(global trial key, canonical edge index e). A traversal that skips an edge to
an already active vertex does not change any other edge's randomness.

This gives paired differences with variance Var(Y_A - Y_B), often MUCH smaller
than Var(Y_A)+Var(Y_B). All batches combine by raw sums and cross-products.
"""
from __future__ import annotations
import hashlib,json,math,os,time
from pathlib import Path
import numpy as np
from numba import njit
from base_engine import _splitmix64
from common import stable_seed
from graph_prep import load_prepared,sha256


@njit(cache=True)
def _cascade(n,ptr,dst,p,seeds,key,seen,queue,stamp):
    front=0;end=0
    for u in seeds:
        if seen[u]!=stamp:
            seen[u]=stamp;queue[end]=u;end+=1
    while front<end:
        u=queue[front];front+=1
        for e in range(ptr[u],ptr[u+1]):
            v=dst[e]
            if seen[v]==stamp:continue
            # Same per-edge Bernoulli coin across ALL seed sets in a trial.
            # Bit 53 of splitmix64 gives a reproducible [0,1) double.
            bits=_splitmix64(key ^ np.uint64(e+1) ^ np.uint64(0xABCD127D))
            coin=float(bits >> np.uint64(11))*(1./9007199254740992.)
            if coin<p[e]:
                seen[v]=stamp;queue[end]=v;end+=1
    return end


@njit(cache=True)
def _evaluate(n,ptr,dst,prob,sets,first,trials,master):
    count=len(sets)
    s=np.zeros(count,np.float64)
    cross=np.zeros((count,count),np.float64)
    seen=np.zeros(n,np.int64);queue=np.empty(n,np.int32)
    vals=np.zeros(count,np.float64)
    stamp=0
    for trial in range(first,first+trials):
        key=_splitmix64(np.uint64(master)^np.uint64(trial+1))
        for j in range(count):
            stamp+=1
            vals[j]=_cascade(n,ptr,dst,prob,sets[j],key,seen,queue,stamp)
            s[j]+=vals[j]
        for i in range(count):
            for j in range(i,count):
                cross[i,j]+=vals[i]*vals[j]
    return s,cross


def selection_records(root,graph_id,K,allow_capped=False):
    """Freeze selection set and order at first evaluation, hash exact seed IDs."""
    base=Path(root)/"selections"/graph_id/("K_"+str(K))
    rows=[]
    import re
    for f in sorted(base.glob("*/rep_*.json")):
        # Monitoring records rep_0.process.json and IRIE checkpoints
        # rep_0.progress.json are *not* seed-selection results.
        if re.fullmatch(r"rep_[0-9]+\.json",f.name) is None:continue
        row=json.loads(f.read_text())
        status=row.get("status")
        if status!="complete" and not (allow_capped and status in
                ("rr_member_cap","rr_set_cap","rss_guard_cap","time_cap")):
            continue
        seeds=row.get("seed_set",[])
        if len(seeds)!=K or len(set(seeds))!=K:
            raise ValueError("Invalid seed set in "+str(f))
        rows.append(dict(label=row["method"]+"/"+f.stem,method=row["method"],
             status=status,seeds=seeds,selection_path=str(f.relative_to(root))))
    if not rows:raise RuntimeError("No complete K-element selected sets in "+str(base))
    return rows


def unique_seed_sets(rows):
    """Canonicalize selected K-subsets and retain every original result label.

    The IC influence is a function of a seed *set*, not its enumeration order.
    As our MC uses a counter-based Bernoulli coin for each (trial, edge),
    different permutations of the SAME seeds produce identical trial values.
    We evaluate each distinct set once and broadcast its results, including
    all pairwise cross-products, to the original method/repetition labels.

    Indices are assigned by first occurrence, ensuring deterministic
    aggregation and making the optimization independent of method names.
    """
    unique=[]
    offsets=[]
    seen={}
    for row in rows:
        seed_set=tuple(sorted(int(v) for v in row["seeds"]))
        if seed_set not in seen:
            seen[seed_set]=len(unique)
            unique.append(seed_set)
        offsets.append(seen[seed_set])
    return np.ascontiguousarray(np.asarray(unique,dtype=np.int32)), np.asarray(offsets,dtype=np.int64)


def selection_sha(rows):
    raw=json.dumps(rows,separators=(",",":"),sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()



def verify_selection_attempts(root,graph_id,K):
    """Refuse to freeze MC labels while planned selection jobs are missing.

    A failed or forecast-skipped selection is allowed IF its process record
    exists; it will not be evaluated, and summarize.py reports its failure.
    A never-attempted selection is not silently omitted from publication MC.
    Small standalone unit fixtures without a manifest remain usable.
    """
    root=Path(root)
    path=root/"manifest.json"
    if not path.exists():
        return
    manifest=json.loads(path.read_text())
    graph_ids={entry["graph_id"]:entry["budgets"] for entry in manifest["graphs"]}
    if graph_id not in graph_ids or K not in graph_ids[graph_id]:
        raise ValueError("MC evaluation not declared in frozen manifest")
    runtime=manifest.get("runtime",{})
    for method in manifest["methods"]:
        stochastic=method.startswith(("IMM_e","SKIM_l",
                     "OPIMC_vanilla_e","SUBSIM_native_e")) or method=="random"
        reps=int(runtime.get("stochastic_repetitions",3) if stochastic
                 else runtime.get("deterministic_repetitions",3))
        folder=root/"selections"/graph_id/("K_"+str(K))/method
        for rep in range(reps):
            selected=folder/("rep_"+str(rep)+".json")
            process=folder/("rep_"+str(rep)+".process.json")
            if not selected.exists() and not process.exists():
                raise RuntimeError("MC selection grid incomplete; missing "
                                   f"{graph_id}/K_{K}/{method}/rep_{rep}")
            if not selected.exists() and process.exists():
                data=json.loads(process.read_text())
                if data.get("stop_reason")=="complete":
                    raise RuntimeError("Worker reported success without "
                                       f"selection artifact: {process}")

def run_batch(root,graph_id,K,index,batch_size,master_seed,
              allow_capped=False,force=False):
    root=Path(root);graphpath=root/"graphs"/graph_id/"graph.npz"
    if not graphpath.exists():raise FileNotFoundError(str(graphpath))
    g=load_prepared(graphpath)
    if not 1<=K<=g.n:raise ValueError("Invalid K")
    verify_selection_attempts(root,graph_id,K)
    selected=selection_records(root,graph_id,K,allow_capped)
    dataset_hash=selection_sha(selected)
    directory=root/"evaluation"/graph_id/("K_"+str(K))
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/("batch_%04d.json"%index)
    if path.exists() and not force:
        old=json.loads(path.read_text())
        if old["selection_sha256"]!=dataset_hash:
            raise RuntimeError("Different selected sets; do not reuse stale evaluation")
        if old["trials"]!=batch_size or old["first_trial"]!=index*batch_size:
            raise RuntimeError("Different trial range; cannot silently resume")
        return old
    sets, original_to_unique=unique_seed_sets(selected)
    if np.any(sets<0) or np.any(sets>=g.n):raise ValueError("Invalid seed vertex index")
    # JIT on a five-node graph; exclude compilation time and retain a log.
    ptr=np.array([0,2,3,3,3,3],np.int64)
    _evaluate(5,ptr,np.array([1,2,3],np.int32),np.full(3,.2),
              np.array([[0],[1]],np.int32),0,1,1234)
    first=index*batch_size
    t0=time.perf_counter()
    unique_sum,unique_cross=_evaluate(
        g.n,g.out_ptr,g.dst,g.prob,sets,first,batch_size,
        stable_seed(master_seed,"mc",graph_id,K))
    elapsed=time.perf_counter()-t0
    # Preserve the ORIGINAL method/repetition order and the complete CRN
    # covariance matrix expected by aggregate() and summarize.py. For
    # duplicate seed sets Y_i == Y_j on every trial, not just in expectation.
    s=unique_sum[original_to_unique]
    # _evaluate fills only the upper triangle of its raw cross-products.
    # Reconstruct symmetry BEFORE mapping the unique-set indices, because
    # those indices are not ordered by method label. Finally restore the
    # original upper-triangular storage convention for aggregate().
    unique_full_cross=unique_cross+np.triu(unique_cross,1).T
    cross=np.triu(unique_full_cross[np.ix_(original_to_unique,original_to_unique)])
    meta=json.loads((root/"graphs"/graph_id/"metadata.json").read_text())
    result=dict(graph_id=graph_id,K=K,graph_sha256=meta["graph_file_sha256"],
        selection_sha256=dataset_hash,labels=[r["label"] for r in selected],
        source_statuses=[r["status"] for r in selected],
        trial_seed=stable_seed(master_seed,"mc",graph_id,K),
        first_trial=first,trials=batch_size,
        count=len(selected),sum=s.tolist(),cross_upper=cross.tolist(),
        unique_seed_sets=len(sets),
        duplicate_seed_sets_eliminated=len(selected)-len(sets),
        evaluation_seconds=elapsed)
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(result))
    os.replace(tmp,path)
    return result


def aggregate(root,graph_id,K,minimum_trials=10000,allow_incomplete=False):
    base=Path(root)/"evaluation"/graph_id/("K_"+str(K))
    paths=sorted(base.glob("batch_*.json"))
    if not paths:raise FileNotFoundError("No MC batches in "+str(base))
    records=[json.loads(f.read_text()) for f in paths]
    first=records[0]
    N=0;s=np.zeros(first["count"]);cross=np.zeros((first["count"],first["count"]))
    ranges=[]
    for r in records:
        for field in ("graph_id","K","graph_sha256","selection_sha256",
                      "labels","source_statuses","trial_seed","count"):
            if r[field]!=first[field]:raise ValueError("Incompatible MC batches at "+field)
        lo=int(r["first_trial"]);hi=lo+int(r["trials"])
        ranges.append((lo,hi));N+=int(r["trials"])
        s+=np.asarray(r["sum"],np.float64)
        cross+=np.asarray(r["cross_upper"],np.float64)
    ranges.sort()
    for j,(lo,hi) in enumerate(ranges):
        if j and lo<ranges[j-1][1]:raise ValueError("Overlapping MC trial ranges!")
    if not allow_incomplete:
        if ranges[0][0]!=0 or any(ranges[i][1]!=ranges[i+1][0]
                                  for i in range(len(ranges)-1)):
            raise ValueError("Missing MC trial range; request --allow-incomplete")
        if N<minimum_trials:raise ValueError(f"Only {N} trials; paper requires {minimum_trials}")
    mu=s/N
    cov=(cross+np.triu(cross,1).T-np.outer(s,s)/N)/max(1,N-1)
    # Sample variance of a paired difference:
    # Var(Y_i-Y_j)=Var(Y_i)+Var(Y_j)-2Cov(Y_i,Y_j).
    ses=np.sqrt(np.maximum(0.,np.diag(cov))/N)
    pair_var=np.diag(cov)[:,None]+np.diag(cov)[None,:]-2*cov
    pair_se=np.sqrt(np.maximum(pair_var,0.)/N)
    n=json.loads((Path(root)/"graphs"/graph_id/"metadata.json").read_text())["n"]
    result=dict(graph_id=graph_id,K=K,trials=N,trial_ranges=ranges,
       complete_protocol=(N>=minimum_trials and ranges[0][0]==0
            and all(ranges[i][1]==ranges[i+1][0] for i in range(len(ranges)-1))),
       labels=first["labels"],source_statuses=first["source_statuses"],
       influence=mu.tolist(),fraction_activated=(mu/n).tolist(),
       standard_error=ses.tolist(),paired_standard_error=pair_se.tolist(),
       total_evaluation_seconds=sum(r["evaluation_seconds"] for r in records),
       graph_sha256=first["graph_sha256"],selection_sha256=first["selection_sha256"])
    out=base/"aggregate.json"
    tmp=out.with_suffix(".tmp");tmp.write_text(json.dumps(result,indent=2))
    os.replace(tmp,out)
    return result
