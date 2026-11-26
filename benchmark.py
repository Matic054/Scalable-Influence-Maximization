#!/usr/bin/env python3
"""Reproducible publication benchmark orchestrator.

Usage examples:
  python benchmark.py all --config configs/smoke.json --out /tmp/im-smoke
  python benchmark.py plan --config configs/publication.json --out results
  python benchmark.py prepare --out results --graph-id <hash>
  python benchmark.py select --out results --graph-id <hash> --K 20
  python benchmark.py evaluate --out results --graph-id <hash> --K 20 --batch 0
  python benchmark.py aggregate --out results --graph-id <hash> --K 20

All stages are idempotent. An immutable manifest records the exact config and
Python source hashes. No stage silently changes an existing experiment.
"""
from __future__ import annotations
import argparse,hashlib,json,os,platform,signal,subprocess,sys,time
from importlib.metadata import version as package_version
from pathlib import Path
import psutil
import numpy as np
import numba
from common import stable_seed
from graph_prep import canonical_case,prepare,sha256
from mc_batches import run_batch,aggregate


HERE=Path(__file__).resolve().parent


def _hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,
                 separators=(",",":")).encode()).hexdigest()


def _fingerprint():
    h=hashlib.sha256()
    for p in sorted(HERE.glob("*.py")):
        h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()


def _K(spec,n):
    if isinstance(spec,int):return int(spec)
    if isinstance(spec,dict) and "fraction" in spec:
        return max(1,int(__import__("math").ceil(n*float(spec["fraction"]))))
    raise ValueError("K must be an integer or {fraction:...}")


def expand(config):
    """Expand *declared* grid. Never generate a different graph per K."""
    entries={}
    for block in config["graph_groups"]:
        kind=block["kind"]
        for name in block["names"]:
            sizes=block.get("sizes",[0]) if kind=="synthetic" else [0]
            for n in sizes:
                repetitions=block.get("realizations",1)
                if isinstance(repetitions,dict):
                    repetitions=repetitions.get(str(n),1)
                for rep in range(int(repetitions)):
                    for model in block.get("models",["heterogeneous"]):
                        for lam in (block.get("lambdas",[1.2]) if model=="heterogeneous" else [1.]):
                            case=dict(kind=kind,name=name,n=int(n),rep=rep,model=model,
                                     **({"lambda":float(lam)} if model=="heterogeneous" else {}))
                            for key in ("degree","low","high","high_fraction"):
                                if key in block:case[key]=block[key]
                            ident=canonical_case(case)
                            ks=sorted(set(_K(x,int(n)) for x in block["budgets"]))
                            # For real graphs, proportional K is resolved after
                            # reading SNAP n; require only absolute K in their
                            # manifest. This prevents silently changing budgets.
                            if kind=="real":
                                if any(isinstance(x,dict) for x in block["budgets"]):
                                    raise ValueError("Real-network fractional K requires a prepared graph; use explicit integers")
                            item=entries.setdefault(ident,dict(graph_id=ident,case=case,budgets=[]))
                            item["budgets"]=sorted(set(item["budgets"]+ks))
    return sorted(entries.values(),key=lambda e:e["graph_id"])


def plan(config_path,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(Path(config_path).read_text())
    cfg_hash=_hash(cfg);source_hash=_fingerprint()
    manifest=dict(schema_version=1,config_sha256=cfg_hash,source_sha256=source_hash,
                  master_seed=int(cfg["master_seed"]),runtime=cfg["runtime"],
                  evaluation=cfg["evaluation"],methods=cfg["methods"],
                  graphs=expand(cfg),host_description=dict(
                      python=sys.version,platform=platform.platform(),
                      cpu=platform.processor(),cores=os.cpu_count(),
                      installed_ram=psutil.virtual_memory().total,
                      numpy_version=np.__version__,numba_version=numba.__version__,
                      psutil_version=psutil.__version__,
                      compiler_environment={k:os.environ.get(k) for k in
                          ("NUMBA_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS",
                           "MKL_NUM_THREADS","NUMEXPR_NUM_THREADS")},
                      matplotlib_version=package_version("matplotlib"),
                      pytest_version=package_version("pytest"),
                      native_binary_sha256=(sha256((HERE/cfg["runtime"].get(
                          "native_binary","third_party/subsim/subsim")).resolve())
                        if (HERE/cfg["runtime"].get(
                          "native_binary","third_party/subsim/subsim")).is_file()
                        else None),
                      native_expected_source_commit="acb095f6464c0de28950b3c14a55b303028f0743",
                      requirements_sha256=sha256(HERE/"requirements.txt")))
    dest=out/"manifest.json"
    if dest.exists():
        old=json.loads(dest.read_text())
        for name in ("config_sha256","source_sha256"):
            if old[name]!=manifest[name]:
                raise RuntimeError("Frozen manifest changed ("+name+
                                   "); use a NEW --out directory")
        return old
    tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(manifest,indent=2))
    os.replace(tmp,dest)
    return manifest


def read_manifest(out):
    target=Path(out)/"manifest.json"
    if not target.exists():raise FileNotFoundError("Run plan first: "+str(target))
    m=json.loads(target.read_text())
    if m["source_sha256"]!=_fingerprint():
        raise RuntimeError("Source changed since plan: refuse to mix benchmark versions")
    return m


def chosen_graphs(m,graph_id):
    jobs=m["graphs"]
    if graph_id:
        jobs=[x for x in jobs if x["graph_id"]==graph_id]
        if not jobs:raise ValueError("Unknown graph ID "+graph_id)
    return jobs


def prepare_graphs(m,out,graph_id=None,force=False):
    for e in chosen_graphs(m,graph_id):
        meta=prepare(e["case"],Path(out)/"graphs"/e["graph_id"],
                    m["master_seed"],m["runtime"].get("data_dir","data"),
                    force=force)
        print("GRAPH",json.dumps({k:meta[k] for k in
                         ("graph_id","n","m","probability_mean")}),flush=True)


def is_random(method):
    return (method.startswith(("IMM_e","SKIM_l","OPIMC_vanilla_e",
                      "SUBSIM_native_e")) or method=="random")


def _monitor(command,timeout_s,ram_bytes,stdout_file):
    """Measure full worker-tree peak RSS, not just main-process heap."""
    import subprocess
    begin=time.monotonic()
    with Path(stdout_file).open("w") as log:
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                   start_new_session=True,env={**os.environ,
                     "NUMBA_NUM_THREADS":"1","OMP_NUM_THREADS":"1",
                     "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
                     "NUMEXPR_NUM_THREADS":"1"},cwd=HERE)
        peak=0;why=None
        while proc.poll() is None:
            try:
                parent=psutil.Process(proc.pid)
                processes=[parent]+parent.children(recursive=True)
                rss=sum((p.memory_info().rss for p in processes
                       if p.is_running()),0)
                peak=max(peak,rss)
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                pass
            if time.monotonic()-begin>timeout_s:
                why="timeout";break
            if ram_bytes and peak>ram_bytes:
                why="memory_limit";break
            time.sleep(.08)
        if why:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            proc.wait()
        else:proc.wait()
    return dict(stop_reason=why or ("complete" if proc.returncode==0 else "error"),
         return_code=proc.returncode,wall_seconds=time.monotonic()-begin,
         peak_worker_tree_rss_bytes=peak,command=command)



def _child_time_budget(selection_timeout_seconds):
    """Positive subprocedure deadline strictly within the worker wall limit.

    Publication runs reserve 30 seconds for worker cleanup at the usual
    1,800-second cap. A short calibration or smoke run must NOT blindly
    subtract 30 seconds from, say, 15 seconds: that would pass a negative
    timeout to IMM and native formatting/selection, immediately failing.
    """
    timeout=float(selection_timeout_seconds)
    if not 0 < timeout < float("inf"):
        raise ValueError("Selection timeout must be positive and finite")
    reserve=min(30.0,max(2.0,timeout*0.1))
    return max(0.1,timeout-reserve)


def irie_feasibility_forecast(root,gid,target_K,rep,timeout_s,multiplier):
    """Conservative scheduling estimate, NOT a measured selection runtime.

    Use the latest smaller-K IRIE checkpoint from the same graph/repetition.
    A checkpoint survives a killed worker, recording the number of genuinely
    completed seeds. Only skip when the linear extrapolation exceeds the
    common time cap by a large prespecified multiple. The approximation is
    not a theorem about IRIE complexity and MUST be reported as forecast.
    """
    if multiplier is None or float(multiplier)<=0:return None
    base=Path(root)/"selections"/gid
    pilots=[]
    for old in base.glob("K_*/IRIE_MIOA/rep_"+str(rep)+".progress.json"):
        try:
            info=json.loads(old.read_text())
            k=int(info["K_completed"])
            seconds=float(info["selection_seconds"])
            if 10<=k<target_K and seconds>0:
                pilots.append((k,seconds,str(old)))
        except (OSError,KeyError,TypeError,ValueError):
            continue
    if not pilots:return None
    k,seconds,source=max(pilots,key=lambda x:x[0])
    predicted=seconds*target_K/k
    if predicted<=float(multiplier)*timeout_s:return None
    return dict(status="predicted_infeasible",K_target=target_K,
        pilot_K=k,pilot_seconds=seconds,predicted_seconds=predicted,
        time_limit_seconds=timeout_s,skip_multiplier=float(multiplier),
        evidence_path=source,note="FORECAST ONLY, NOT OBSERVED TIMEOUT")

def select(m,out,graph_id=None,only_k=None,only_method=None,only_rep=None):
    out=Path(out);runtime=m["runtime"]
    if any(x.startswith(("OPIMC_vanilla_e","SUBSIM_native_e"))
           for x in m["methods"]):
        binary=Path(runtime.get("native_binary","third_party/subsim/subsim"))
        if not binary.is_absolute():binary=HERE/binary
        recorded=m["host_description"].get("native_binary_sha256")
        if recorded is not None and (
                not binary.is_file() or sha256(binary)!=recorded):
            raise RuntimeError("Native binary changed since plan; new --out required")
    for gcase in chosen_graphs(m,graph_id):
        gid=gcase["graph_id"]
        graph=out/"graphs"/gid/"graph.npz"
        if not graph.is_file():raise FileNotFoundError("Prepare first: "+str(graph))
        meta=json.loads((out/"graphs"/gid/"metadata.json").read_text())
        for K in gcase["budgets"]:
            if only_k is not None and only_k!=K:continue
            if K>meta["n"]:
                print("SKIP_K_EXCEEDS_N",gid,K,meta["n"],flush=True);continue
            # Deterministically shuffle method order for each graph/K.
            # Every method still sees the same graph and runner; rotation
            # mitigates systematic order/thermal effects across instances.
            method_order=list(m["methods"])
            np.random.default_rng(stable_seed(
                m["master_seed"],"method_order",gid,K)).shuffle(method_order)
            for method in method_order:
                if only_method is not None and method!=only_method:continue
                total=(int(runtime.get("stochastic_repetitions",3)) if
                       is_random(method) else int(runtime.get("deterministic_repetitions",3)))
                for rep in range(total):
                    if only_rep is not None and rep!=only_rep:continue
                    folder=out/"selections"/gid/("K_"+str(K))/method
                    folder.mkdir(parents=True,exist_ok=True)
                    path=folder/("rep_"+str(rep)+".json")
                    if path.exists():
                        done=json.loads(path.read_text())
                        if done["method"]==method and done["K"]==K:
                            print("RESUME_SELECTION",gid,K,method,rep,flush=True);continue
                        raise RuntimeError("Selection collision "+str(path))
                    if method=="IRIE_MIOA":
                        forecast=irie_feasibility_forecast(out,gid,K,rep,
                            float(runtime.get("selection_timeout_seconds",1800)),
                            runtime.get("irie_forecast_skip_factor",0))
                        if forecast is not None:
                            (folder/("rep_"+str(rep)+".process.json")).write_text(
                                json.dumps(dict(stop_reason="predicted_infeasible",
                                  **{k:v for k,v in forecast.items() if k!="status"}),
                                  indent=2))
                            print("IRIE_PREDICTED_INFEASIBLE",gid,K,rep,
                                  round(forecast["predicted_seconds"],1),
                                  "pilot_K",forecast["pilot_K"],flush=True)
                            continue
                    log=folder/("rep_"+str(rep)+".log")
                    progress=folder/("rep_"+str(rep)+".progress.json")
                    jobseed=stable_seed(m["master_seed"],"selection",gid,K,method,rep)
                    native_binary=runtime.get("native_binary","third_party/subsim/subsim")
                    if not Path(native_binary).is_absolute():
                        native_binary=str((HERE/native_binary).resolve())
                    command=[sys.executable,str(HERE/"worker.py"),"--graph",str(graph.resolve()),
                             "--method",method,"--K",str(K),"--seed",str(jobseed),
                             "--output",str(path.resolve()),"--progress",str(progress.resolve()),
                             "--native-binary",native_binary,"--max-rr-sets",
                             str(runtime.get("max_rr_sets",8000000)),
                             "--max-rr-members",str(runtime.get("max_rr_members",80000000)),
                             "--rss-bytes",str(int(float(runtime.get("max_rss_gib",10))*1024**3)),
                             "--rr-timeout",str(_child_time_budget(
                                 runtime.get("selection_timeout_seconds",1800))),
                             "--native-timeout",str(_child_time_budget(
                                 runtime.get("selection_timeout_seconds",1800)))]
                    stats=_monitor(command,float(runtime.get("selection_timeout_seconds",1800)),
                               int(float(runtime.get("max_rss_gib",10))*1024**3),log)
                    procpath=folder/("rep_"+str(rep)+".process.json")
                    procpath.write_text(json.dumps(stats,indent=2))
                    if path.exists():
                        d=json.loads(path.read_text())
                        d["peak_worker_tree_rss_bytes"]=stats["peak_worker_tree_rss_bytes"]
                        d["worker_wall_seconds"]=stats["wall_seconds"]
                        d["selection_rep"]=rep
                        d["graph_sha256"]=meta["graph_file_sha256"]
                        path.write_text(json.dumps(d,indent=2))
                        print("SELECTION",gid,K,method,rep,d["status"],
                             round(d["selection_seconds"],4),flush=True)
                    else:
                        print("FAILED_SELECTION",gid,K,method,rep,stats["stop_reason"],
                              "see",str(log),flush=True)


def evaluate(m,out,graph_id=None,only_k=None,only_batch=None):
    settings=m["evaluation"]
    size=int(settings.get("batch_size",2500))
    count=int(settings.get("batches",4))
    for g in chosen_graphs(m,graph_id):
        for K in g["budgets"]:
            if only_k is not None and K!=only_k:continue
            for i in range(count):
                if only_batch is not None and i!=only_batch:continue
                row=run_batch(out,g["graph_id"],K,i,size,m["master_seed"],
                      allow_capped=bool(settings.get("evaluate_capped_rr",False)))
                print("MC_BATCH",g["graph_id"],K,i,row["trials"],
                        round(row["evaluation_seconds"],3),flush=True)


def aggregate_all(m,out,graph_id=None,only_k=None,allow_incomplete=False):
    for g in chosen_graphs(m,graph_id):
        for K in g["budgets"]:
            if only_k is not None and K!=only_k:continue
            row=aggregate(out,g["graph_id"],K,
                   minimum_trials=int(m["evaluation"]["min_trials"]),
                   allow_incomplete=allow_incomplete)
            print("AGGREGATE",g["graph_id"],K,row["trials"],
                    {name:round(mean,3) for name,mean
                     in zip(row["labels"],row["influence"])},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["plan","prepare","select","evaluate","aggregate","all"])
    p.add_argument("--config",default=None,help="Required for plan/all")
    p.add_argument("--out",required=True)
    p.add_argument("--graph-id")
    p.add_argument("--K",type=int,default=None)
    p.add_argument("--method",default=None)
    p.add_argument("--rep",type=int,default=None)
    p.add_argument("--batch",type=int,default=None)
    p.add_argument("--allow-incomplete",action="store_true")
    p.add_argument("--force",action="store_true",help="Only affects graph preparation")
    a=p.parse_args()
    if a.stage in ("plan","all"):
        if not a.config:p.error("--config is required for plan/all")
        m=plan(a.config,a.out)
    else:m=read_manifest(a.out)
    if a.stage in ("prepare","all"):prepare_graphs(m,a.out,a.graph_id,a.force)
    if a.stage in ("select","all"):select(m,a.out,a.graph_id,a.K,a.method,a.rep)
    if a.stage in ("evaluate","all"):evaluate(m,a.out,a.graph_id,a.K,a.batch)
    if a.stage in ("aggregate","all"):
        aggregate_all(m,a.out,a.graph_id,a.K,a.allow_incomplete)
    if a.stage=="plan":
        print("PLANNED",len(m["graphs"]),"immutable graph configurations",
              "sha256",m["source_sha256"],flush=True)
        for g in m["graphs"]:print("PLAN_CASE",g["graph_id"],g["case"],g["budgets"])

if __name__=="__main__":main()
