#!/usr/bin/env python3
"""Regenerate the paper analyses from staged records, without simulations."""
from __future__ import annotations
import argparse
from collections import defaultdict, Counter
from pathlib import Path
import math
import statistics
import subprocess
import sys
from prepare_results import read_csv, write_csv, batching, summarize_batching

HERE=Path(__file__).resolve().parent

def number(value):
    if value in ("",None):
        return None
    v=float(value)
    return v if math.isfinite(v) else None

def near_gt(a,b):
    return a-b > 1e-10*max(1,abs(a),abs(b))

def all_main_pareto(light,accurate,out):
    combined={}
    for path in (light/"heuristics/tables/case_level.csv",
                 light/"ale_rr/tables/case_level.csv",
                 accurate/"tables/case_level.csv"):
        for r in read_csv(path):
            k=(r["graph_id"],int(r["K"]),r["method"])
            val=(number(r["influence"]),number(r["runtime_seconds"]))
            if k in combined and combined[k]!=val:
                # Original means can differ only at the final floating-point digit.
                old=combined[k]
                if any((a is None)!=(b is None) or
                       (a is not None and not math.isclose(a,b,rel_tol=1e-12))
                       for a,b in zip(old,val)):
                    raise ValueError(f"duplicate analysis values disagree: {k}")
            combined[k]=val
    groups=defaultdict(list)
    for (gid,k,m),(s,t) in combined.items():
        if s is not None and t is not None:
            groups[gid,k].append((m,s,t))
    counts=Counter()
    available=Counter()
    detail=[]
    for (gid,k),rows in sorted(groups.items()):
        for m,s,t in rows:
            dominated=any(q!=m and qt<=t and not near_gt(s,qs)
                          and (qt<t or near_gt(qs,s)) for q,qs,qt in rows)
            available[m]+=1
            counts[m]+=not dominated
            detail.append(dict(graph_id=gid,K=k,method=m,influence=s,
                runtime_seconds=t,on_pareto=not dominated))
    write_csv(out/"pareto_all_main_methods.csv",
              [dict(method=m,available=available[m],pareto=counts[m])
               for m in sorted(available,key=lambda m:(-counts[m],m))])
    write_csv(out/"pareto_all_main_methods_per_case.csv",detail)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True,help="Directory from prepare_results.py")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--horizons",type=Path,help="Original 255-row horizon_results.csv")
    p.add_argument("--lightweight-only",action="store_true",
                   help="Explicitly skip horizon-dependent figures and combined Pareto table")
    args=p.parse_args()
    if not args.lightweight_only and args.horizons is None:
        args.horizons=args.data/"analysis"/"horizon_results.csv"
        if not args.horizons.is_file():
            p.error("full reproduction needs the staged horizon_results.csv or --horizons; or use --lightweight-only")
    if args.out.exists():
        p.error("--out must not exist")
    data=args.data.resolve()/"analysis"
    raw=data/"raw.csv"
    timing=data/"local_timing_method_summary.csv"
    paired=data/"paired_method_comparisons.csv"
    rows,excluded=batching(read_csv(raw),read_csv(data/"runtime_provenance.csv"))
    args.out.mkdir(parents=True)
    write_csv(args.out/"batching_cases.csv",rows)
    write_csv(args.out/"batching_summary.csv",summarize_batching(rows))
    common=["--raw",str(raw),"--timing",str(timing),"--paired",str(paired),
            "--no-exploratory"]
    light=args.out/"lightweights"
    subprocess.run([sys.executable,str(HERE/"plot_publication_lightweights_2026_11_23.py"),
                    *common,"--out",str(light)],check=True)
    if args.lightweight_only:
        print("Partial reproduction: no horizon-dependent figures or combined Pareto table.")
        return
    accurate=args.out/"accurate"
    subprocess.run([sys.executable,str(HERE/"plot_publication_accurate_methods_with_capped_imm_clean.py"),
                    *common,"--horizons",str(args.horizons.resolve()),"--out",str(accurate)],check=True)
    all_main_pareto(light,accurate,args.out)
    from manuscript_tables import calculate
    calculate(data,args.horizons.resolve(),args.out/'manuscript_tables')
    print("Paper analysis completed. Check the individual input-hash manifests and manuscript values.")
if __name__=="__main__":
    main()
