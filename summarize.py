#!/usr/bin/env python3
"""Generate auditable paper tables and the two requested K-curves.

Read ONLY immutable benchmark result files; never regenerate seed sets, run
Monte Carlo, or pick the best stochastic seed set during analysis. Every
individual selection is preserved in raw.csv. Summary values group independent
method repetitions on the SAME graph and K without hiding failures.
"""
from __future__ import annotations
import argparse,csv,json,re,statistics,math
from collections import defaultdict
from pathlib import Path
import numpy as np


def records(root):
    root=Path(root)
    manifest=json.loads((root/"manifest.json").read_text())
    raw=[]
    for spec in manifest["graphs"]:
        gid=spec["graph_id"]
        if not (root/"graphs"/gid/"metadata.json").exists():continue
        meta=json.loads((root/"graphs"/gid/"metadata.json").read_text())
        for K in spec["budgets"]:
            kdir=root/"selections"/gid/("K_"+str(K))
            aggregate_path=root/"evaluation"/gid/("K_"+str(K))/"aggregate.json"
            evaluation=json.loads(aggregate_path.read_text()) if aggregate_path.exists() else None
            scores={}
            if evaluation is not None:
                scores={k:{"spread":v,"spread_se":se,
                             "fraction_activated":fraction,
                             "mc_trials":evaluation["trials"],
                             "mc_complete":evaluation["complete_protocol"]}
                    for k,v,se,fraction in zip(
                        evaluation["labels"],evaluation["influence"],
                        evaluation["standard_error"],
                        evaluation["fraction_activated"])}
            for method in manifest["methods"]:
                mdir=kdir/method
                nreps=(manifest["runtime"].get("stochastic_repetitions",3)
                       if method.startswith(("IMM_e","SKIM_l","OPIMC_vanilla_e",
                               "SUBSIM_native_e")) or method=="random" else
                       manifest["runtime"].get("deterministic_repetitions",3))
                for rep in range(int(nreps)):
                    stem="rep_"+str(rep)
                    file=mdir/(stem+".json")
                    process=mdir/(stem+".process.json")
                    selected=json.loads(file.read_text()) if file.exists() else {}
                    proc=json.loads(process.read_text()) if process.exists() else {}
                    quality=scores.get(method+"/"+stem,{})
                    raw.append(dict(graph_id=gid,dataset=spec["case"]["name"],
                        graph_kind=spec["case"]["kind"],model=spec["case"]["model"],
                        n=meta["n"],m=meta["m"],K=K,method=method,rep=rep,
                        status=selected.get("status",proc.get("stop_reason","not_run")),
                        selection_seconds=selected.get("selection_seconds"),
                        worker_wall_seconds=proc.get("wall_seconds"),
                        peak_rss_bytes=proc.get("peak_worker_tree_rss_bytes"),
                        influence=quality.get("spread"),
                        influence_se=quality.get("spread_se"),
                        fraction_activated=quality.get("fraction_activated"),
                        mc_trials=quality.get("mc_trials"),
                        mc_complete=quality.get("mc_complete"),
                        graph_sha256=meta["graph_file_sha256"]))
    return raw


def summarize(raw):
    groups=defaultdict(list)
    for r in raw:
        groups[(r["graph_id"],r["K"],r["method"])].append(r)
    output=[]
    for (gid,K,method),rows in sorted(groups.items()):
        representative=rows[0]
        complete=[r for r in rows if r["status"]=="complete"]
        times=[r["selection_seconds"] for r in complete
               if r["selection_seconds"] is not None]
        spread=[r["influence"] for r in complete
                if r["influence"] is not None]
        ses=[r["influence_se"] for r in complete if r["influence_se"] is not None]
        status_counts={name:sum(r['status']==name for r in rows)
                       for name in sorted(set(r['status'] for r in rows))}
        output.append(dict(graph_id=gid,dataset=representative["dataset"],
            graph_kind=representative["graph_kind"],
            model=representative["model"],n=representative["n"],
            m=representative["m"],K=K,method=method,
            attempted=sum(r["status"] not in ("not_run","predicted_infeasible")
                          for r in rows),
            completed=len(complete),
            status_counts=json.dumps(status_counts,sort_keys=True),
            failures=";".join(sorted(set(r["status"] for r in rows
                                         if r["status"]!="complete"))),
            median_selection_seconds=statistics.median(times) if times else None,
            mean_selection_seconds=statistics.mean(times) if times else None,
            selection_runtime_iqr_seconds=(float(np.percentile(times,75)-np.percentile(times,25))
                 if len(times)>1 else None),
            min_selection_seconds=min(times) if times else None,
            max_selection_seconds=max(times) if times else None,
            mean_influence=statistics.mean(spread) if spread else None,
            across_selection_sd=statistics.stdev(spread) if len(spread)>1 else None,
            mean_mc_se=statistics.mean(ses) if ses else None,
            mc_trials=representative["mc_trials"],
            mc_complete=representative["mc_complete"]))
    return output



def paired_method_comparisons(root):
    """Compare mean evaluated influence of each method using paired MC trials.

    This computes Monte Carlo uncertainty CONDITIONAL on the independently
    selected seed sets. Variation across stochastic selection repetitions is
    shown separately in summary.csv and must not be conflated with this SE.

    If Z_i are evaluated seed sets on common live-edge trials, the standard
    errors of their means satisfy:
       Cov(mean Z_i, mean Z_j) = (se_i² + se_j² - paired_se_ij²)/2.
    For a method-average difference, apply vector weights +1/r_A and -1/r_B
    to this covariance matrix. This uses the joint CRN information that would
    be lost by treating MC estimates as independent.
    """
    root=Path(root)
    manifest=json.loads((root/"manifest.json").read_text())
    results=[]
    for spec in manifest["graphs"]:
        gid=spec["graph_id"]
        for K in spec["budgets"]:
            target=root/"evaluation"/gid/f"K_{K}"/"aggregate.json"
            if not target.exists():
                continue
            data=json.loads(target.read_text())
            if not data.get("complete_protocol",False):
                continue
            labels=list(data["labels"])
            source_status=data.get("source_statuses",["complete"]*len(labels))
            methods=defaultdict(list)
            for i,(label,status) in enumerate(zip(labels,source_status)):
                if status=="complete":
                    methods[label.split("/rep_")[0]].append(i)
            se=np.asarray(data["standard_error"],dtype=float)
            pair=np.asarray(data["paired_standard_error"],dtype=float)
            mu=np.asarray(data["influence"],dtype=float)
            if pair.shape!=(len(labels),len(labels)):
                raise ValueError("Malformed paired MC standard-error matrix")
            cov=(se[:,None]**2+se[None,:]**2-pair**2)/2.
            for ia,A in enumerate(sorted(methods)):
                for B in sorted(methods)[ia+1:]:
                    weights=np.zeros(len(labels),dtype=float)
                    weights[methods[A]]=1.0/len(methods[A])
                    weights[methods[B]]=-1.0/len(methods[B])
                    diff=float(weights@mu)
                    var=float(weights@cov@weights)
                    if var < -1.e-8:
                        raise ValueError("Negative paired variance; review MC covariance")
                    results.append(dict(graph_id=gid,dataset=spec["case"]["name"],
                        K=K,method_a=A,method_b=B,
                        repetitions_a=len(methods[A]),repetitions_b=len(methods[B]),
                        influence_difference_a_minus_b=diff,
                        paired_mc_standard_error=math.sqrt(max(0.,var)),
                        mc_trials=int(data["trials"]),
                        interpretation="MC SE conditional on selected seed sets"))
    return results

def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def plot_graph(rows,graph_id,out):
    """Axes emphasize absolute IC spread; separate normalization is explicitly relative."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chosen=[r for r in rows if r["graph_id"]==graph_id]
    methods=sorted(set(r["method"] for r in chosen))
    title=f"{chosen[0]['dataset']}: {chosen[0]['model']}, n={chosen[0]['n']}"
    plots=[("median_selection_seconds","time_vs_K","Selection time (seconds)"),
           ("mean_influence","influence_vs_K","Expected activated vertices")]
    for metric,name,ylabel in plots:
        fig,ax=plt.subplots(figsize=(10,6))
        plotted=False
        for method in methods:
            data=sorted((r for r in chosen if r["method"]==method and
                        r[metric] is not None),key=lambda r:r["K"])
            if not data:continue
            plotted=True
            ax.plot([r["K"] for r in data],[r[metric] for r in data],
                    marker="o",linewidth=1.3,markersize=3.8,label=method)
        if plotted:
            ax.set_xlabel("Seed set size K");ax.set_ylabel(ylabel)
            ax.set_title(title)
            if metric=="median_selection_seconds":ax.set_yscale("log")
            ax.grid(alpha=.25);ax.legend(fontsize=7,loc="best",ncol=2)
            fig.tight_layout()
            fig.savefig(out/(graph_id+"_"+name+".png"),dpi=180)
        plt.close(fig)
    # A separate relative-quality figure reveals close methods without
    # hiding influence differences on a logarithmic absolute-influence axis.
    if any(r["mean_influence"] is not None for r in chosen):
        best={}
        for r in chosen:
            if r["mean_influence"] is not None:
                best[r["K"]]=max(best.get(r["K"],0.),r["mean_influence"])
        fig,ax=plt.subplots(figsize=(10,6))
        for method in methods:
            data=sorted((r for r in chosen if r["method"]==method and
                        r["mean_influence"] is not None),key=lambda r:r["K"])
            if not data:continue
            ys=[100*(r["mean_influence"]/best[r["K"]]) for r in data]
            ax.plot([r["K"] for r in data],ys,
                    marker="o",linewidth=1.3,markersize=3.8,label=method)
        ax.set_xlabel("Seed set size K")
        ax.set_ylabel("Influence / best measured at same K (%)")
        ax.set_title(title+" (relative-quality detail, NOT approximation ratio)")
        ax.grid(alpha=.25);ax.legend(fontsize=7,loc="best",ncol=2)
        fig.tight_layout();fig.savefig(out/(graph_id+"_relative_quality.png"),dpi=180)
        plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,help="Frozen benchmark results directory")
    p.add_argument("--graph-id")
    p.add_argument("--no-plots",action="store_true")
    a=p.parse_args()
    root=Path(a.out);raw=records(root)
    if not raw:raise RuntimeError("No selection records found")
    summary=summarize(raw)
    figures=root/"analysis";figures.mkdir(parents=True,exist_ok=True)
    write_csv(figures/"raw.csv",raw)
    write_csv(figures/"summary.csv",summary)
    write_csv(figures/"paired_method_comparisons.csv",
              paired_method_comparisons(root))
    groups=sorted(set(row["graph_id"] for row in raw))
    if a.graph_id:groups=[x for x in groups if x==a.graph_id]
    if not a.no_plots:
        for gid in groups:plot_graph(summary,gid,figures)
    print("ANALYSIS_COMPLETE",json.dumps(dict(rows=len(raw),
          summary=len(summary),graphs=len(groups),
          csv=str(figures/"summary.csv"))),flush=True)


if __name__=="__main__":main()
