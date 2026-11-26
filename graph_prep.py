"""Graph construction, canonicalization, edge probabilities, and immutable artifacts.

Standalone: only sibling modules plus NumPy/Numba are required.  See README.md
for the distinction between *source node labels* and dense internal vertex IDs.
"""
from __future__ import annotations
from pathlib import Path
import hashlib, json, os, time
import numpy as np
from base_datasets import DATASETS, read_edges_chunked, graph_from_edges
from base_engine import prepare_graph, PreparedGraph
from scaling_graphs import synthetic_scaling_graph
from wc_probability_models import make_latents, assign_probabilities
from common import stable_seed


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def canonical_case(c):
    """Canonical case hash excludes K and selection method, enabling graph reuse."""
    return hashlib.sha256(json.dumps(c,sort_keys=True,separators=(",",":")).encode()).hexdigest()[:20]


def load_prepared(path):
    """All consumers use the same immutable numeric graph, never regenerate probabilities."""
    with np.load(path,allow_pickle=False) as z:
        g=PreparedGraph(int(z["n"]),*(np.ascontiguousarray(z[k]) for k in
          ("src","dst","prob","rev","in_ptr","in_src","in_prob","out_ptr")))
    if g.n<=0 or len(g.src)!=len(g.prob) or len(g.src)!=len(g.dst):
        raise ValueError("Malformed saved graph")
    return g


def _parse_real(name,data_dir):
    if name not in DATASETS:raise ValueError("Unsupported SNAP dataset "+str(name))
    filename,bidirectional,plain_header=DATASETS[name]
    path=Path(data_dir)/filename
    if not path.is_file():
        raise FileNotFoundError("Missing original SNAP source "+str(path))
    # The loader parses integer labels, removes self-loops and duplicate arcs,
    # and calls np.unique(..., return_inverse=True) to assign ascending original
    # labels consecutive integers 0,...,n-1. An undirected input is stored
    # as two directed arcs per edge. Historical NetHEPT IDs are kept intact.
    n,s,d,original_labels=read_edges_chunked(
        path,bidirectional=bidirectional,plain_header=plain_header,
        keep_original_ids=(name=="NetHEPT"))
    return n,s,d,original_labels,{"source_path":str(path.resolve()),
        "source_sha256":sha256(path),"undirected_expanded":bidirectional,
        "plain_header_removed":plain_header,"source_filename":filename}


def prepare(case,graph_dir,master_seed,data_dir,force=False):
    """Prepare each unique (topology, probability model) exactly once.

    The graph-generation seed excludes probability model and lambda so that
    both WC and heterogeneous/lambda sweeps use the SAME underlying topology.
    The latent source-activity seed also excludes lambda: only the strength
    coefficient changes. The resulting graph.npz is a canonical CSR-compatible
    representation shared by all methods.
    """
    graph_dir=Path(graph_dir)
    graph_dir.mkdir(parents=True,exist_ok=True)
    saved=graph_dir/"graph.npz";metap=graph_dir/"metadata.json"
    if saved.exists() and metap.exists() and not force:
        meta=json.loads(metap.read_text())
        if meta.get("graph_file_sha256")!=sha256(saved):
            raise ValueError("Prepared graph checksum mismatch; refuse to reuse "+str(saved))
        return meta
    if saved.exists() and not force:
        raise RuntimeError("Incomplete graph artifact; explicitly request --force to replace")
    t0=time.perf_counter()
    kind=case["kind"];name=case["name"];n=int(case.get("n",0));rep=int(case.get("rep",0))
    topology_seed=stable_seed(master_seed,"topology",kind,name,n,rep)
    if kind=="synthetic":
        if n<5:raise ValueError("Synthetic graphs require at least five nodes")
        degree=int(case.get("degree",8))
        raw=synthetic_scaling_graph(name,n,topology_seed,degree,"WC")
        actual_n=raw.n;src=raw.src;dst=raw.dst
        original_labels=None
        source=dict(generator=name,requested_n=n,requested_mean_degree=degree)
    elif kind=="real":
        actual_n,src,dst,original_labels,source=_parse_real(name,data_dir)
    else:raise ValueError("Unknown graph kind "+str(kind))
    if actual_n>=2**31:
        raise ValueError("Numba adjacency indexes use signed int32 node IDs")
    # The minimal graph representation canonicalizes arcs with
    # lexsort((dst,src)); destination CSR additionally uses stable argsort(dst).
    src=np.ascontiguousarray(src,dtype=np.int32)
    dst=np.ascontiguousarray(dst,dtype=np.int32)
    indegree=np.bincount(dst,minlength=actual_n)
    model=case.get("model","heterogeneous")
    lam=float(case.get("lambda",1.2))
    if model=="wc":
        p=1./indegree[dst].astype(np.float64)
    elif model=="heterogeneous":
        latents=make_latents(actual_n,src,stable_seed(master_seed,
                "activities",kind,name,n,rep),low=float(case.get("low",.2)),
                high=float(case.get("high",1.8)),
                high_fraction=float(case.get("high_fraction",.5)))
        p=assign_probabilities("exp_source_mixture",lam,src,dst,indegree,latents)
    else:raise ValueError("Unsupported probability model: "+model)
    if not np.all(np.isfinite(p)) or np.any(p<0) or np.any(p>1):
        raise ValueError("IC probabilities must be finite and in [0,1]")
    raw=graph_from_edges(actual_n,src,dst,p)
    g=prepare_graph(raw)
    if len(g.src) and (np.any(g.src==g.dst) or np.any(np.diff(
          g.src.astype(np.int64)*g.n+g.dst)<=0)):
        raise AssertionError("Canonical arcs must have no self-loops or duplicates")
    temp=graph_dir/"graph.building.npz"
    np.savez(temp,n=np.int64(g.n),src=g.src,dst=g.dst,prob=g.prob,
             rev=g.rev,in_ptr=g.in_ptr,in_src=g.in_src,
             in_prob=g.in_prob,out_ptr=g.out_ptr)
    os.replace(temp,saved)
    if original_labels is not None:
        # This array maps *internal* IDs back to original SNAP integer labels.
        np.save(graph_dir/"original_node_labels.npy",original_labels)
    # Simple interpretable descriptors for paper tables. Degree statistics
    # use the final directed arcs; reciprocity is the fraction of arcs whose
    # reverse arc is also present. Computing them once at preparation time
    # avoids graph statistics work inside the timed selection algorithms.
    outdegree=np.diff(g.out_ptr)
    indegree_final=np.diff(g.in_ptr)
    reciprocity=(float(np.mean(g.rev>=0)) if len(g.src) else 0.)
    meta=dict(case=case,graph_id=canonical_case(case),n=int(g.n),m=len(g.src),
        topology_seed=topology_seed,prob_model=model,lambda_value=lam,
        probability_mean=float(g.prob.mean()),
        expected_live_edges=float(g.prob.sum()),
        mean_outdegree=float(outdegree.mean()),
        max_outdegree=int(outdegree.max()),
        max_indegree=int(indegree_final.max()),
        isolated_vertices=int(np.count_nonzero((outdegree+indegree_final)==0)),
        reciprocal_arc_fraction=reciprocity,
        probability_min=float(g.prob.min()),probability_max=float(g.prob.max()),
        graph_file_sha256=sha256(saved),source=source,
        preparation_seconds=time.perf_counter()-t0)
    t=graph_dir/"metadata.building.json";t.write_text(json.dumps(meta,indent=2))
    os.replace(t,metap)
    return meta
