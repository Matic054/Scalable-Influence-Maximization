#!/usr/bin/env python3
"""Stage the original publication archive and local timing CSV, then regenerate
the batching ablation. No selection or MC is performed. Source paths are
removed from public CSVs; original graph/selection hashes are retained.
"""
from __future__ import annotations
import argparse
import csv
import io
import json
import math
import statistics as st
import sys
import hashlib
from collections import defaultdict
from pathlib import Path
import zipfile

METHODS = ("IPL_T3", "DMP_T2", "DMP_T5")
BUDGETS = (20, 100, 1000)
ARCHIVE_FILES = (
    "analysis/raw.csv", "analysis/summary.csv",
    "analysis/paired_method_comparisons.csv", "analysis/runtime_provenance.csv",
    "analysis/selection_status_counts.csv", "provenance/source_inventory.csv",
    "provenance/cross_budget_graph_hash_variations.csv",
    "provenance/unevaluated_selection_slots.csv",
)

def key(row):
    return row["graph_id"], int(row["K"]), row["method"]

def repkey(row):
    return (*key(row), int(row["rep"]))

def index(rows, key_fn):
    result = {}
    for row in rows:
        k = key_fn(row)
        if k in result:
            raise ValueError(f"duplicate key: {k}")
        result[k] = row
    return result

def read_zip_csv(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))

def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    if not rows:
        raise ValueError(f"no rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def percentile(values, q):
    """Linear interpolation, equivalent to numpy.quantile default."""
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    i = math.floor(pos)
    j = math.ceil(pos)
    return ordered[i] + (ordered[j] - ordered[i]) * (pos - i)

def batching(raw, provenance):
    prov = index(provenance, repkey)
    original = index(raw, repkey)
    if original.keys() != prov.keys():
        raise ValueError("raw/provenance repetition keys disagree")
    for k,r in original.items():
        if "selection_status" in prov[k] and r["status"] != prov[k]["selection_status"]:
            raise ValueError(f"raw/provenance status mismatch: {k}")
    grouped = defaultdict(list)
    for r in raw:
        grouped[key(r)].append(r)
    cases = sorted({(r["graph_id"], int(r["K"])) for r in raw})
    out = []
    exclusions = defaultdict(int)
    for m in METHODS:
        for gid, k in cases:
            a = grouped.get((gid, k, m + "_sequential"), [])
            b = grouped.get((gid, k, m + "_propc8_ordinary"), [])
            if ({int(r["rep"]) for r in a} != {0, 1, 2}
                or {int(r["rep"]) for r in b} != {0, 1, 2}
                or not all(r["status"] == "complete" for r in a+b)):
                exclusions[(m, "incomplete")] += 1
                continue
            hosts = {prov[repkey(r)]["host_class"] for r in a+b}
            if len(hosts) != 1:
                exclusions[(m, "mixed_host_class")] += 1
                continue
            if len({r["graph_sha256"] for r in a+b}) != 1:
                raise ValueError(f"graph hash mismatch: {gid}, {k}, {m}")
            if not all(float(r["mc_trials"]) == 10000 and r["mc_complete"].lower() == "true" for r in a+b):
                raise ValueError(f"invalid MC protocol: {gid}, {k}, {m}")
            ta, tb = (st.median(float(r["selection_seconds"]) for r in x) for x in (a,b))
            sa, sb = (st.mean(float(r["influence"]) for r in x) for x in (a,b))
            if not all(math.isfinite(x) and x > 0 for x in (ta,tb,sa,sb)):
                raise ValueError("invalid runtime or influence")
            out.append(dict(method=m, graph_id=gid, K=k, dataset=a[0]["dataset"],
                model=a[0]["model"], host_class=next(iter(hosts)),
                speedup=ta/tb, spread_loss_pct=100*(1-sb/sa)))
    return out, exclusions

def summarize_batching(rows):
    results = []
    for m in METHODS:
        for budget in ("all", *BUDGETS, "K>=500"):
            subset = [r for r in rows if r["method"] == m and
                       (budget == "all" or r["K"] == budget or
                        (budget == "K>=500" and r["K"] >= 500))]
            if not subset:
                continue
            losses = [r["spread_loss_pct"] for r in subset]
            results.append(dict(method=m, K=budget, cases=len(subset),
                median_speedup=st.median(r["speedup"] for r in subset),
                median_spread_loss_pct=st.median(losses),
                mean_spread_loss_pct=st.mean(losses),
                p95_spread_loss_pct=percentile(losses, .95)))
    return results

def timing_metadata_matches(t,s):
    # Original timing driver stores n=0 for real-network case specifications.
    return (t["dataset"] == s["dataset"] and t["model"] == s["model"]
            and (int(t["n"]) == int(s["n"]) or
                 (int(t["n"]) == 0 and s["graph_kind"] == "real")))

def validate(raw, summary, timing):
    raw_ix = index(raw, repkey)
    summary_ix = index(summary, key)
    timing_ix = index(timing, key)
    cases = {(r["graph_id"], int(r["K"])) for r in raw}
    methods = {r["method"] for r in raw}
    timed_methods = {r["method"] for r in timing}
    if (len(cases), len(methods), len(raw_ix), len(summary_ix), len(timed_methods), len(timing_ix)) != (263,19,14991,4997,13,3419):
        raise ValueError("not the frozen publication corpus")
    if set(raw_ix) != {(g,k,m,p) for g,k in cases for m in methods for p in range(3)}:
        raise ValueError("incomplete publication repetition grid")
    if set(summary_ix) != {(g,k,m) for g,k in cases for m in methods}:
        raise ValueError("incomplete summary grid")
    if set(timing_ix) != {(g,k,m) for g,k in cases for m in timed_methods}:
        raise ValueError("incomplete local timing grid")
    if any(r["dataset"] == "NetHEPT" for r in raw):
        raise ValueError("unexpected excluded dataset")
    for k,t in timing_ix.items():
        s=summary_ix[k]
        if not timing_metadata_matches(t,s):
            raise ValueError(f"timing/quality metadata mismatch: {k}")
    return summary_ix, timing_ix

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--timing",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        p.error("output must be new or empty")
    with zipfile.ZipFile(args.archive) as z:
        records={n:read_zip_csv(z,n) for n in ARCHIVE_FILES}
    raw=records["analysis/raw.csv"]
    summary=records["analysis/summary.csv"]
    provenance=records["analysis/runtime_provenance.csv"]
    timing=read_csv(args.timing)
    summary_ix,timing_ix=validate(raw,summary,timing)
    # Check exact keys against the released config, not just row counts.
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root))
    from benchmark import expand
    cfg=json.loads((root/"configs/publication_v1.json").read_text())
    expected={(g["graph_id"], k, m) for g in expand(cfg)
              for k in g["budgets"] for m in cfg["methods"]}
    if set(summary_ix)!=expected:
        raise ValueError("archived case/method keys differ from release config")
    tcfg=json.loads((root/"configs/publication_timing.json").read_text())
    expected_timing={k for k in expected if k[2] in tcfg["methods"]}
    if set(timing_ix)!=expected_timing:
        raise ValueError("local timing method keys differ from release config")
    rows,excluded=batching(raw,provenance)
    # Retain scientific identifiers and statuses, not private absolute paths.
    for name, items in records.items():
        clean=[{k:v for k,v in r.items() if k not in ("source","aggregate_source","source_graph_dir")} for r in items]
        if clean:
            write_csv(args.out/name,clean)
    write_csv(args.out/"analysis/local_timing_method_summary.csv",timing)
    write_csv(args.out/"analysis/batching_cases.csv",rows)
    write_csv(args.out/"analysis/batching_summary.csv",summarize_batching(rows))
    merged=[]
    for k,t in sorted(timing_ix.items()):
        s=summary_ix[k]
        merged.append(dict(**s,local_completed=t["complete"],
            local_rr_capped=t["rr_capped"],local_status_counts=t["status_counts"],
            local_median_complete_seconds=t["median_complete_seconds"],
            local_median_capped_seconds=t["median_capped_seconds"],
            timing_source="separate_local_timing_campaign"))
    write_csv(args.out/"analysis/publication_timing_quality.csv",merged)
    report=dict(archive_sha256=sha(args.archive),timing_sha256=sha(args.timing),
        graph_budget_cases=263, original_slots=len(raw), evaluated_slots=sum(bool(r["influence"]) for r in raw),
        timing_rows=len(timing), exclusions=[dict(method=m,reason=r,cases=n) for (m,r),n in sorted(excluded.items())],
        notes=["Historical batching timings use matching recorded host class, not verified identical hardware.",
               "The local timing summary has no graph hashes; key and metadata consistency checked, not byte identity.",
               "Local timings and original quality originate from separate executions.",
               "Original source path fields removed from staged public CSVs.",
               "DMP horizon records are separate inputs and are not synthesized here."])
    (args.out/"release_data_manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
