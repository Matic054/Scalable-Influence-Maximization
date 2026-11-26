"""Verify segmented MC jobs preserve frozen trial ranges and safe resumption."""
import json
from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark import plan,prepare_graphs
from mc_batches import aggregate
from audits.run_mc_slice import run_slice


def _fixture(tmp_path):
    conf=dict(master_seed=1312,graph_groups=[
        dict(kind="synthetic",names=["ER"],sizes=[30],realizations=1,
             models=["heterogeneous"],lambdas=[1.2],degree=4,budgets=[2])],
        methods=["weighted_degree"],
        runtime=dict(data_dir=str(tmp_path),deterministic_repetitions=1,
                     stochastic_repetitions=1),
        evaluation=dict(batch_size=7,batches=3,min_trials=21,
                        evaluate_capped_rr=False))
    path=tmp_path/"config.json"
    path.write_text(json.dumps(conf))
    root=tmp_path/"result"
    m=plan(path,root)
    gid=m["graphs"][0]["graph_id"]
    prepare_graphs(m,root,gid)
    folder=root/"selections"/gid/"K_2"/"weighted_degree"
    folder.mkdir(parents=True)
    (folder/"rep_0.json").write_text(
        json.dumps(dict(method="weighted_degree",K=2,status="complete",
                        seed_set=[0,1])))
    return root,gid


def test_mc_slices_produce_exact_aggregate_and_resume(tmp_path):
    root,gid=_fixture(tmp_path)
    first=run_slice(root,gid,2,0,2,max_seconds=35,batch_timeout_seconds=20)
    second=run_slice(root,gid,2,2,1,max_seconds=35,batch_timeout_seconds=20)
    assert first["completed"] and second["completed"]
    assert [x["batch"] for x in first["batches"]]==[0,1]
    again=run_slice(root,gid,2,0,2,max_seconds=35,batch_timeout_seconds=20)
    assert again["completed"]
    assert all(x["action"]=="verify_existing" for x in again["batches"])
    result=aggregate(root,gid,2,minimum_trials=21)
    assert result["trials"]==21
    assert result["complete_protocol"]
    assert result["trial_ranges"]==[(0,7),(7,14),(14,21)]
    for i in range(3):
        record=json.loads((root/"evaluation"/gid/"K_2"/f"batch_{i:04d}.json").read_text())
        assert record["first_trial"]==7*i
        assert record["trials"]==7


def test_mc_slice_respects_range_and_wall_limit(tmp_path):
    root,gid=_fixture(tmp_path)
    with pytest.raises(ValueError,match="outside"):
        run_slice(root,gid,2,2,2)
    with pytest.raises(ValueError,match="strictly positive"):
        run_slice(root,gid,2,0,1,max_seconds=0)
    incomplete=run_slice(root,gid,2,0,2,max_seconds=.01,
                         batch_timeout_seconds=10)
    assert not incomplete["completed"]
    assert incomplete["batches"][0]["status"]=="slice_budget_exhausted"
    assert not (root/"evaluation"/gid/"K_2"/"batch_0000.json").exists()
