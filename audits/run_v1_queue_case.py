#!/usr/bin/env python3
"""Run ONE validated, bounded publication graph/K case in a GitHub matrix job.

This runner does not change the publication protocol: 19 named algorithms,
three repetitions each, K as declared, and 40 x 250 paired MC trials.
It limits the *orchestration time* of one graph/K and saves each intermediate
artifact for inspection. If a stage exhausts its budget, the job fails,
the partial results are uploaded by the workflow, and later waves do not start.

All computational work runs on the same standard ubuntu-latest runner type.
No reduced MC budgets, pilot caps or result substitution are permitted.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]

# When this file is invoked as `python audits/run_publication_queue_case.py`,
# Python puts `audits/` (not its parent directory) on sys.path. Add the
# standalone package directory explicitly so sibling modules can be imported
# independent of the caller's PYTHONPATH or current working directory.
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

# Import all sibling modules at program startup. In particular, invoking
# `--help` must detect a broken standalone module path before a publication
# run wastes time completing 57 selections and only then fails on import.
from mc_batches import verify_selection_attempts
from summarize import records


def run(*args,seconds=None):
    cmd=[sys.executable,*map(str,args)]
    if seconds is not None:
        # GNU timeout terminates the command's process group, including its
        # selected method worker, instead of orphaning nested subprocesses.
        cmd=["timeout","--signal=TERM","--kill-after=8s",
             str(int(seconds))+"s",*cmd]
    print("PUBLICATION_COMMAND",cmd,flush=True)
    begin=time.monotonic()
    p=subprocess.run(cmd,cwd=ROOT,check=False)
    print("PUBLICATION_COMMAND_DONE","returncode",p.returncode,
          "wall_seconds",round(time.monotonic()-begin,2),flush=True)
    if p.returncode:
        raise RuntimeError(f"Publication stage failed/was time-capped: {cmd} exit={p.returncode}")


def execute(name,n,rep,model,K,out,selection_budget,mc_budget,batch_budget):
    t0=time.monotonic()
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    run(ROOT/"benchmark.py","plan","--config",
        ROOT/"configs"/"publication_v1.json","--out",out)
    manifest=json.loads((out/"manifest.json").read_text())
    matching=[x for x in manifest["graphs"]
              if x["case"]["name"]==name
              and int(x["case"]["n"])==n
              and int(x["case"]["rep"])==rep
              and x["case"]["model"]==model]
    if len(matching)!=1:
        raise ValueError(f"Not exactly one frozen publication graph: "
                         f"{(name,n,rep,model)}, count={len(matching)}")
    target=matching[0]
    if K not in target["budgets"]:
        raise ValueError(f"K={K} is not an approved budget: {target['budgets']}")
    gid=target["graph_id"]
    print("PUBLICATION_CASE",json.dumps(dict(graph_id=gid,case=target["case"],
        K=K,expected_methods=len(manifest["methods"]),repetitions=3,
        trials=manifest["evaluation"]["batch_size"]*
               manifest["evaluation"]["batches"])),flush=True)

    # The publication graph is an immutable, SHA256-checked artifact.
    # When an earlier successfully prepared graph for this SAME frozen graph
    # case is restored, do not redownload SNAP data: the original SNAP
    # source hash is already recorded in metadata.json, and graph_prep.prepare
    # verifies graph.npz against graph_file_sha256. This is essential if
    # Stanford's download host is temporarily unavailable.
    #
    # Restore ONLY the graph directory (never an older run's manifest,
    # selections, or MC batches), as the evaluation policy may have changed.
    prepared_graph=out/"graphs"/gid/"graph.npz"
    prepared_meta=out/"graphs"/gid/"metadata.json"
    if prepared_graph.is_file() and prepared_meta.is_file():
        info=json.loads(prepared_meta.read_text())
        if info.get("case")!=target["case"] or info.get("graph_id")!=gid:
            raise ValueError("Restored graph metadata is not the requested frozen case")
        print("PUBLICATION_REUSE_IMMUTABLE_GRAPH",gid,
              info.get("graph_file_sha256"),flush=True)
    else:
        # Source archive remains the original published SNAP download.
        # Never substitute another network if SNAP is unavailable.
        run(ROOT/"audits"/"fetch_snap_case.py",name,"--data-dir",ROOT/"data")
    run(ROOT/"benchmark.py","prepare","--out",out,"--graph-id",gid)
    run(ROOT/"benchmark.py","select","--out",out,"--graph-id",gid,
        "--K",K,seconds=selection_budget)

    # Even if the selection driver exits 0, reject missing method/repetition
    # artifacts. Completed selection and explicitly recorded failure are
    # both legitimate outcomes; absent attempts are NOT.
    verify_selection_attempts(out,gid,K)

    run(ROOT/"audits"/"run_mc_slice.py","--out",out,"--graph-id",gid,
        "--K",K,"--start",0,"--count",40,"--max-seconds",mc_budget,
        "--batch-timeout-seconds",batch_budget,seconds=mc_budget+12)
    run(ROOT/"benchmark.py","aggregate","--out",out,"--graph-id",gid,"--K",K)
    run(ROOT/"summarize.py","--out",out,"--graph-id",gid,"--no-plots")
    agg=json.loads((out/"evaluation"/gid/f"K_{K}"/"aggregate.json").read_text())
    if not agg["complete_protocol"] or agg["trials"]!=10000:
        raise AssertionError("Incomplete publication MC protocol")
    first=json.loads((out/"evaluation"/gid/f"K_{K}"/"batch_0000.json").read_text())
    rows=[x for x in records(out) if x["graph_id"]==gid and x["K"]==K]
    stats={}
    for x in rows:
        stats[x["status"]]=stats.get(x["status"],0)+1
    if len(rows)!=len(manifest["methods"])*3:
        raise AssertionError("Missing publication selection labels in summary")
    info=dict(graph_id=gid,case=target["case"],K=K,
              trials=agg["trials"],statuses=stats,
              evaluated_labels=len(agg["labels"]),
              distinct_seed_sets=first["unique_seed_sets"],
              duplicates_eliminated=first["duplicate_seed_sets_eliminated"],
              wall_seconds=round(time.monotonic()-t0,2))
    (out/"case_report.json").write_text(json.dumps(info,indent=2))
    print("PUBLICATION_CASE_COMPLETE",json.dumps(info),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--n",type=int,required=True)
    p.add_argument("--rep",type=int,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--K",type=int,required=True)
    p.add_argument("--out",default="publication_results")
    p.add_argument("--selection-budget-seconds",type=int,default=420)
    p.add_argument("--mc-budget-seconds",type=int,default=300)
    p.add_argument("--batch-budget-seconds",type=int,default=90)
    a=p.parse_args()
    execute(a.name,a.n,a.rep,a.model,a.K,a.out,
            a.selection_budget_seconds,a.mc_budget_seconds,
            a.batch_budget_seconds)


if __name__=="__main__":
    main()
