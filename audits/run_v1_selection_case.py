#!/usr/bin/env python3
"""Publication-quality graph/K seed selection ONLY; no Monte Carlo simulation.

All 19 original methods, frozen runtime caps, 3 repetitions, intact seed lists
and run metadata on a standard GitHub Actions runner. Preserve each original
graph and manifest for separate CPU-machine deterministic 10k-trial MC.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from graph_prep import sha256
from mc_batches import verify_selection_attempts,selection_records,selection_sha


def call(*args,seconds=None):
    cmd=[sys.executable,*map(str,args)]
    if seconds is not None:
        cmd=["timeout","--signal=TERM","--kill-after=8s",str(int(seconds))+"s",*cmd]
    print("PUBLICATION_SELECTION_COMMAND",cmd,flush=True)
    started=time.monotonic()
    p=subprocess.run(cmd,cwd=ROOT,check=False)
    print("PUBLICATION_SELECTION_COMMAND_DONE",p.returncode,
          round(time.monotonic()-started,2),flush=True)
    if p.returncode:raise RuntimeError(f"Selection stage failed: {cmd} exit={p.returncode}")


def execute(name,n,rep,model,K,out,selection_seconds):
    t0=time.monotonic()
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    call(ROOT/"benchmark.py","plan","--config",ROOT/"configs"/"publication_v1.json","--out",out)
    m=json.loads((out/"manifest.json").read_text())
    chosen=[g for g in m["graphs"] if
            g["case"]["name"]==name and int(g["case"]["n"])==n
            and int(g["case"]["rep"])==rep and g["case"]["model"]==model]
    if len(chosen)!=1 or K not in chosen[0]["budgets"]:
        raise ValueError("Case/K missing from immutable publication manifest")
    entry=chosen[0]
    gid=entry["graph_id"]
    graph_path=out/"graphs"/gid/"graph.npz"
    meta_path=out/"graphs"/gid/"metadata.json"
    if graph_path.is_file() and meta_path.is_file():
        meta=json.loads(meta_path.read_text())
        if meta.get("graph_id")!=gid or meta.get("case")!=entry["case"]:
            raise RuntimeError("Prepared graph metadata mismatch")
        if sha256(graph_path)!=meta["graph_file_sha256"]:
            raise RuntimeError("Prepared graph SHA mismatch")
        print("PUBLICATION_SELECTION_REUSE_GRAPH",gid,flush=True)
    else:
        call(ROOT/"audits"/"fetch_snap_case.py",name,"--data-dir",ROOT/"data")
    call(ROOT/"benchmark.py","prepare","--out",out,"--graph-id",gid)
    call(ROOT/"benchmark.py","select","--out",out,"--graph-id",gid,
         "--K",K,seconds=selection_seconds)
    verify_selection_attempts(out,gid,K)
    rows=selection_records(out,gid,K,allow_capped=True)
    if not rows:
        raise RuntimeError("No valid K-element seed sets returned by any method")
    # Original protocol permits explicitly recorded failed/forecast-skipped attempts.
    # verify_selection_attempts validated all 57 attempted slots above.
    # Do not misreport an unselected/failed method as a seed set.
    graphmeta=json.loads(meta_path.read_text())
    if sha256(graph_path)!=graphmeta["graph_file_sha256"]:
        raise RuntimeError("Original graph changed during selection")
    stats={}
    for r in rows:stats[r["status"]]=stats.get(r["status"],0)+1
    report=dict(graph_id=gid,case=entry["case"],K=K,
                stage="selection_only",mc_trials_completed=0,
                planned_mc_trials=10000,
                method_repetitions_attempted=57,evaluatable_labels=len(rows),
                statuses=stats,graph_sha256=graphmeta["graph_file_sha256"],
                selection_sha256=selection_sha(rows),
                source_sha256=m["source_sha256"],config_sha256=m["config_sha256"],
                elapsed_runner_stage_seconds=round(time.monotonic()-t0,2))
    (out/"case_report.json").write_text(json.dumps(report,indent=2))
    print("PUBLICATION_SELECTION_COMPLETE",json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--n",required=True,type=int)
    p.add_argument("--rep",required=True,type=int)
    p.add_argument("--model",required=True)
    p.add_argument("--K",required=True,type=int)
    p.add_argument("--out",default="publication_results")
    p.add_argument("--selection-budget-seconds",type=int,default=1200)
    x=p.parse_args()
    execute(x.name,x.n,x.rep,x.model,x.K,x.out,x.selection_budget_seconds)


if __name__=="__main__":main()
