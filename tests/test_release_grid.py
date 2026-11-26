import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark import expand
from release.prepare_results import percentile, batching, summarize_batching, timing_metadata_matches

def config(name):
    return json.loads((ROOT/"configs"/name).read_text())

def cases(cfg):
    return {(g["graph_id"], k):g["case"] for g in expand(cfg) for k in g["budgets"]}

def test_release_grid_preserves_original_graph_keys_and_methods():
    historical=config("publication.json")
    release=config("publication_v1.json")
    expected={k:v for k,v in cases(historical).items() if v["name"]!="NetHEPT"}
    assert len(cases(historical))==267
    assert len(expected)==263
    assert cases(release)==expected
    for field in ("master_seed","runtime","evaluation","methods"):
        assert release[field]==historical[field]
    assert len(release["methods"])==19
    assert release["evaluation"]["batch_size"]*release["evaluation"]["batches"]==10000

def test_timing_and_horizon_grids():
    release=config("publication_v1.json")
    timing=config("publication_timing.json")
    horizons=config("dmp_horizons.json")
    assert cases(timing)==cases(release)
    assert len(timing["methods"])==13
    assert set(timing["methods"])<=set(release["methods"])
    assert cases(horizons)=={k:v for k,v in cases(release).items() if v["kind"]=="real"}
    assert len(cases(horizons))==51
    assert horizons["methods"]==[f"DMP_T{t}_propc8_ordinary" for t in range(1,6)]

def test_batching_ablation_signed_loss_and_mixed_hosts():
    rows=[]; provenance=[]
    for m in ("IPL_T3_sequential","IPL_T3_propc8_ordinary"):
        for rep in range(3):
            r=dict(graph_id="g",K="20",method=m,rep=str(rep),dataset="ER",model="wc",
                status="complete",graph_sha256="hash",mc_trials="10000",mc_complete="True",
                selection_seconds="10" if m.endswith("sequential") else "2",
                influence="100" if m.endswith("sequential") else "101")
            rows.append(r)
            provenance.append(dict(**r,host_class="local_command"))
    result,_=batching(rows,provenance)
    assert len(result)==1
    assert result[0]["speedup"]==5
    assert abs(result[0]["spread_loss_pct"]+1)<1e-10
    assert summarize_batching(result)[0]["cases"]==1
    provenance[-1]["host_class"]="github_runner_command"
    result,excluded=batching(rows,provenance)
    assert not result and excluded[("IPL_T3","mixed_host_class")]==1
    assert percentile([0,10],.95)==9.5


def test_real_timing_uses_zero_as_graph_size_placeholder():
    s=dict(dataset="Pokec",model="heterogeneous",n="1632803",graph_kind="real")
    t=dict(dataset="Pokec",model="heterogeneous",n="0")
    assert timing_metadata_matches(t,s)
    assert not timing_metadata_matches(t,dict(s,graph_kind="synthetic"))
    assert not timing_metadata_matches(dict(t,n="123"),s)
