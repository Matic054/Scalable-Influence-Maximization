"""Statistical reporting regression tests for publication benchmark outputs.

These use deliberately tiny in-memory result rows. They do not rerun selection,
diffusion, or load benchmark artifacts: summaries must be pure postprocessing.
"""
import math
from summarize import summarize


def _row(rep, status, seconds=None, influence=None, se=None):
    return dict(graph_id="fixture", dataset="toy", graph_kind="synthetic",
                model="wc", n=20, m=40, K=2, method="test_method",
                rep=rep, status=status, selection_seconds=seconds,
                influence=influence, influence_se=se,
                mc_trials=10000 if influence is not None else None,
                mc_complete=True if influence is not None else None)


def test_summary_keeps_failures_and_excludes_them_from_quality_and_timing():
    raw = [
        _row(0, "complete", 1.0, 5.0, .1),
        _row(1, "complete", 2.0, 7.0, .2),
        _row(2, "complete", 8.0, 6.0, .3),
        _row(3, "timeout", None, None, None),
        _row(4, "predicted_infeasible", None, None, None),
        _row(5, "not_run", None, None, None),
    ]
    rows = summarize(raw)
    assert len(rows) == 1
    result = rows[0]
    assert result["completed"] == 3
    assert result["attempted"] == 4
    assert result["median_selection_seconds"] == 2.0
    assert result["mean_selection_seconds"] == 11.0/3.0
    assert result["min_selection_seconds"] == 1.0
    assert result["max_selection_seconds"] == 8.0
    assert result["mean_influence"] == 6.0
    assert result["mean_mc_se"] == .2
    assert math.isclose(result["across_selection_sd"], 1.0)
    import json
    counts = json.loads(result["status_counts"])
    assert counts == {"complete": 3, "not_run": 1,
                      "predicted_infeasible": 1, "timeout": 1}
    assert set(result["failures"].split(";")) == {
        "timeout", "predicted_infeasible", "not_run"
    }


def test_summary_no_successes_does_not_invent_runtime_or_influence():
    result = summarize([
        _row(0, "timeout"),
        _row(1, "not_run"),
    ])[0]
    assert result["completed"] == 0
    assert result["attempted"] == 1
    assert result["median_selection_seconds"] is None
    assert result["mean_selection_seconds"] is None
    assert result["mean_influence"] is None
    assert result["selection_runtime_iqr_seconds"] is None
