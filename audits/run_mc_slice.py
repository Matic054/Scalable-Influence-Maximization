#!/usr/bin/env python3
"""Run a bounded slice of the *frozen* publication MC evaluation.

One Actions job need not evaluate all 10,000 trials. It can execute some
250-trial batches, upload their JSON files, and resume later in another job.

Each batch runs in its OWN subprocess. This gives a hard per-batch wall-clock
deadline, avoids runaway graph cascades, and preserves every completed batch
on disk if a later batch times out. Trial ranges remain the original
(index * batch_size, (index+1) * batch_size), so CRN reproducibility is
unchanged by slicing, retrying, or moving the work between jobs.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def run_slice(out,graph_id,K,start,count,*,max_seconds=3300.,
              batch_timeout_seconds=900.):
    out=Path(out).resolve()
    manifest=json.loads((out/"manifest.json").read_text())
    case=next((g for g in manifest["graphs"] if g["graph_id"]==graph_id),None)
    if case is None or K not in case["budgets"]:
        raise ValueError("Graph/K not in the immutable manifest")
    max_batches=int(manifest["evaluation"]["batches"])
    if not(0<=start<max_batches and count>=1 and start+count<=max_batches):
        raise ValueError("Requested batch range is outside publication protocol")
    if max_seconds<=0 or batch_timeout_seconds<=0:
        raise ValueError("Time budgets must be strictly positive")

    start_time=time.monotonic()
    deadline=start_time+max_seconds
    records=[]
    for idx in range(start,start+count):
        existing=out/"evaluation"/graph_id/f"K_{K}"/f"batch_{idx:04d}.json"
        if existing.exists():
            # Let the normal run_batch reuse check validate the frozen
            # selection hash and trial range. Do NOT silently skip the call.
            action="verify_existing"
        else:
            action="compute"
        budget=min(float(batch_timeout_seconds),deadline-time.monotonic()-3.)
        if budget<=0:
            records.append(dict(batch=idx,status="slice_budget_exhausted"))
            break
        cmd=[sys.executable,str(ROOT/"benchmark.py"),"evaluate",
             "--out",str(out),"--graph-id",graph_id,"--K",str(K),
             "--batch",str(idx)]
        t0=time.monotonic()
        try:
            result=subprocess.run(cmd,cwd=ROOT,check=False,
                                  timeout=budget,capture_output=True,text=True)
            status="complete" if result.returncode==0 else "error"
            print("PUBLICATION_MC_BATCH",idx,action,status,
                  "elapsed",round(time.monotonic()-t0,3),
                  "stdout",result.stdout[-1500:],
                  "stderr",result.stderr[-1500:],flush=True)
        except subprocess.TimeoutExpired:
            status="timeout"
            print("PUBLICATION_MC_BATCH",idx,action,status,
                  "limit_seconds",round(budget,1),flush=True)
        records.append(dict(batch=idx,status=status,action=action,
                            wall_seconds=time.monotonic()-t0))
        if status!="complete":
            break

    result=dict(graph_id=graph_id,K=K,requested_start=start,
                requested_count=count,
                run_wall_seconds=time.monotonic()-start_time,
                batch_timeout_seconds=batch_timeout_seconds,
                max_seconds=max_seconds,batches=records,
                completed=(len(records)==count and all(
                    x["status"]=="complete" for x in records)))
    reportdir=out/"evaluation"/graph_id/f"K_{K}"
    reportdir.mkdir(parents=True,exist_ok=True)
    (reportdir/f"slice_{start:04d}_{start+count:04d}.json").write_text(
        json.dumps(result,indent=2))
    print("PUBLICATION_MC_SLICE",json.dumps(result),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    parser.add_argument("--graph-id",required=True)
    parser.add_argument("--K",required=True,type=int)
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--count",type=int,default=10)
    parser.add_argument("--max-seconds",type=float,default=3300.)
    parser.add_argument("--batch-timeout-seconds",type=float,default=900.)
    args=parser.parse_args()
    result=run_slice(args.out,args.graph_id,args.K,args.start,args.count,
                     max_seconds=args.max_seconds,
                     batch_timeout_seconds=args.batch_timeout_seconds)
    if not result["completed"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
