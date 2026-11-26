#!/usr/bin/env python3
"""Direct empirical audit of original qtguo/subsim WEIGHTS RR generators.

Compile audits/native_rr_probe.cpp against the PINNED upstream source. The
probe calls upstream HyperGraph::BuildRRsets for both vanilla and SUBSIM, then
reports membership frequencies conditional on the uniformly sampled root.
The oracle below independently enumerates EVERY live-edge graph; it does not
reimplement the authors' sampling code or rely on our Numba RR routines.

This is a distribution test, NOT a bitwise sequence-parity test: each sampler
uses different random-number consumption.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys
import numpy as np
# Executed as `python audits/native_rr_distribution.py`; add standalone
# benchmark root because Python otherwise puts audits/ on sys.path[0].
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from base_datasets import graph_from_edges
from base_engine import prepare_graph
from native_opim import prepare_native_graph,run_native


def exact_rr_membership(n, src, dst, prob):
    """Return P(u is in RR(root)) by complete 2^m IC enumeration."""
    m=len(src)
    if m>18:
        raise ValueError("Oracle is intended only for tiny graphs")
    result=np.zeros((n,n),np.float64)
    joint=np.zeros((n,1<<n),np.float64)
    for mask in range(1<<m):
        weight=1.
        predecessor=[[] for _ in range(n)]
        for i,(u,v,p) in enumerate(zip(src,dst,prob)):
            if mask&(1<<i):
                weight*=p
                predecessor[int(v)].append(int(u))
            else:
                weight*=(1.-p)
        if weight==0.:
            continue
        for root in range(n):
            reached={root}
            queue=[root]
            while queue:
                current=queue.pop()
                for u in predecessor[current]:
                    if u not in reached:
                        reached.add(u)
                        queue.append(u)
            mask_rr=0
            for u in reached:
                result[root,u]+=weight
                mask_rr |= 1<<u
            joint[root,mask_rr]+=weight
    return result,joint


def run_probe(binary,stem,vanilla,count,seed):
    out=subprocess.run([str(binary),str(stem),str(int(vanilla)),
                        str(count),str(seed)],check=True,
                       stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    lines=out.stdout.strip().splitlines()
    n,reported=map(int,lines[0].split())
    if reported!=count or len(lines)<n+1:
        raise AssertionError("Malformed native RR probe output")
    rows=np.asarray([[int(x) for x in line.split()] for line in lines[1:n+1]],
                     dtype=np.int64)
    if rows.shape!=(n,n+1):
        raise AssertionError("Unexpected native RR matrix shape")
    roots=rows[:,0]
    membership=rows[:,1:]
    if int(roots.sum())!=count:
        raise AssertionError("Missing native RR samples")
    if not np.array_equal(membership.diagonal(),roots):
        raise AssertionError("RR root not contained in its own RR set")
    histogram=np.zeros((n,1<<n),np.int64)
    for line in lines[n+1:]:
        fields=line.split()
        if len(fields)!=4 or fields[0]!="H":
            raise AssertionError("Malformed native RR histogram line: "+line)
        r,mask,freq=map(int,fields[1:])
        if not(0<=r<n and 0<=mask<(1<<n) and freq>0):
            raise AssertionError("Out-of-range RR histogram entry")
        histogram[r,mask]+=freq
    if not np.array_equal(histogram.sum(axis=1),roots):
        raise AssertionError("Native joint RR-set histogram totals do not match roots")
    return roots,membership,histogram


def run_audit(probe,upstream,workdir,samples):
    # Includes a directed cycle, a deterministically-live arc, high and low
    # edge probabilities, and several different incoming probabilities per
    # destination. This exercises both the direct Bernoulli and low-p geometric
    # thinning branches of the upstream skewed sampler.
    rows=[
        (0,1,.96), (2,1,.18), (3,1,.025), (1,4,.82),
        (4,5,.075), (5,2,.35), (0,5,.12), (6,5,.014),
        (4,2,.51), (2,4,.22), (3,6,1.0),
    ]
    g=prepare_graph(graph_from_edges(7,
        np.array([r[0] for r in rows],np.int32),
        np.array([r[1] for r in rows],np.int32),
        np.array([r[2] for r in rows],np.float64)))
    # Native graph storage uses float32; use precisely those probabilities
    # in the oracle, so any disagreement tests sampling, not rounding.
    oracle,joint_oracle=exact_rr_membership(
        g.n,g.src,g.dst,g.prob.astype(np.float32).astype(np.float64))
    np.testing.assert_allclose(joint_oracle.sum(axis=1),1.,rtol=0.,atol=1e-12)
    # prepare_native_graph calls the authors' original -func=format path.
    workdir.mkdir(parents=True,exist_ok=True)
    graph_file=workdir/"original_graph.npz"
    folder,name,prep=prepare_native_graph(g,graph_file,upstream,timeout=90)
    stem=folder/name
    assert (folder/(name+".vec.rvs.graph")).exists()
    for vanilla in (True,False):
        root_counts,counts,full_sets=run_probe(
            probe,stem,vanilla,samples,seed=745637+int(vanilla))
        for root in range(g.n):
            # Six-sigma acceptance with an additional 0.007 absolute
            # allowance for rounding/rare root-frequency variability.
            sample_size=int(root_counts[root])
            assert sample_size>samples//(g.n*2), (root,sample_size)
            observed=counts[root]/sample_size
            sd=np.sqrt(oracle[root]*(1.-oracle[root])/sample_size)
            tolerance=6.*sd+.007
            diff=np.abs(observed-oracle[root])
            if np.any(diff>tolerance):
                offender=int(np.argmax(diff-tolerance))
                raise AssertionError(
                    f"Native RR distribution mismatch vanilla={vanilla}, "
                    f"root={root}, vertex={offender}: sampled={observed[offender]}, "
                    f"exact={oracle[root,offender]}, allowed={tolerance[offender]}")
        # Test the JOINT law of the entire set, not merely its marginals.
        # With roughly 12,800 samples per root and a small effective support,
        # total-variation deviations should be far below 0.06.
        empirical_joint=full_sets/root_counts[:,None]
        tv=.5*np.abs(empirical_joint-joint_oracle).sum(axis=1)
        assert float(tv.max())<.06, (
            f"Full RR-set distribution mismatch vanilla={vanilla}: "
            f"TV by root={tv.tolist()}")
        root_expected=samples/g.n
        assert np.all(np.abs(root_counts-root_expected)
                      <6.*np.sqrt(samples*(1./g.n)*(1.-1./g.n)))
        print(f"NATIVE_RR_PARITY_PASS vanilla={vanilla} samples={samples} "
              f"root_min={int(root_counts.min())} max_abs_error="
              f"{float(np.max(np.abs(counts/root_counts[:,None]-oracle))):.6f} "
              f"max_total_variation={float(tv.max()):.6f}",
              flush=True)

    # The *real* native executable, not just the directly seeded RR probe,
    # must reproduce its selected seeds and certificate with an explicit
    # independent run seed. Re-running intentionally targets the same output
    # filenames, also checking that stale artifacts are not reused.
    for method in ("OPIMC_vanilla_e0.2","SUBSIM_native_e0.2"):
        first,m1=run_native(g,graph_file,method,2,binary=upstream,timeout=90,
                            seed=442737)
        second,m2=run_native(g,graph_file,method,2,binary=upstream,timeout=90,
                             seed=442737)
        assert first==second,(method,first,second)
        for field in ("native_reported_rr_sets","native_reported_approx",
                      "native_reported_influence","native_rng_seed"):
            assert m1[field]==m2[field],(method,field,m1[field],m2[field])
        assert m1["native_rng_reproducible"]
        assert m1["native_algorithm_initialization_seconds"]>=0
        assert m1["native_seed_patch_sha256"]
        print("NATIVE_SEEDED_SELECTION_PASS",method,"seed",m1["native_rng_seed"],
              "rr_sets",m1["native_reported_rr_sets"],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--native",default="third_party/subsim/subsim")
    parser.add_argument("--probe",default="audits/native_rr_probe")
    parser.add_argument("--workdir",default="native_rr_audit_tmp")
    parser.add_argument("--samples",type=int,default=90000)
    args=parser.parse_args()
    run_audit(Path(args.probe).resolve(),Path(args.native).resolve(),
              Path(args.workdir).resolve(),args.samples)


if __name__=="__main__":
    main()
