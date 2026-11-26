"""Publication policy: empirically evaluate capped but valid RR seed sets.

A cap means the IMM approximation guarantee is unavailable, *not* that the
returned K-subset has no influence. The independent IC evaluator must accept
a capped K-subset when the frozen config requests it, retain its status, and
never report it as certified/completed IMM. This test uses a tiny reproducible
synthetic graph and is independent of third-party native implementations.
"""
import json
from pathlib import Path

from graph_prep import canonical_case,prepare
from mc_batches import run_batch,aggregate


def test_capped_rr_seed_sets_are_evaluated_but_not_certified(tmp_path):
    case=dict(kind="synthetic",name="ER",n=40,rep=0,
              model="heterogeneous",**{"lambda":1.2},degree=5)
    gid=canonical_case(case)
    prepare(case,tmp_path/"graphs"/gid,20261026,tmp_path)
    K=3
    base=tmp_path/"selections"/gid/f"K_{K}"
    for method,status,seeds in (
        ("DMP_T2_sequential","complete",[0,1,2]),
        ("IMM_e0.1","rr_member_cap",[3,4,5]),
    ):
        path=base/method/"rep_0.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(dict(method=method,K=K,status=status,
                                       seed_set=seeds)))

    accepted=run_batch(tmp_path,gid,K,0,20,20261026,allow_capped=True)
    assert accepted["count"]==2
    assert accepted["source_statuses"]==["complete","rr_member_cap"]
    summary=aggregate(tmp_path,gid,K,minimum_trials=20)
    assert summary["complete_protocol"]
    assert summary["source_statuses"]==["complete","rr_member_cap"]
    assert len(summary["influence"])==2
    assert 3<=summary["influence"][1]<=40

    # The old exclusion policy excludes IMM, *without* calling it completed.
    excluded=run_batch(tmp_path,gid,K,1,20,20261026,allow_capped=False)
    assert excluded["count"]==1
    assert excluded["source_statuses"]==["complete"]
    # The frozen selection fingerprint prevents merging different policies.
    import pytest
    with pytest.raises(ValueError,match="Incompatible MC batches"):
        aggregate(tmp_path,gid,K,minimum_trials=40)
