import pytest
from analysis.summarize import compare, inference, summarize
from analysis.verify import stats


def test_seed_equal_weight_and_failure_guard():
    plan = dict(seeds=[1, 2, 3], inference=dict(rng=99031, replicates=20000))
    levels = ["a", "b"]
    pairs = {
        (s, k, m): {"position": 1.0}
        for s in plan["seeds"]
        for k in levels
        for m in ["scaled", "ekf"]
    }
    for s in plan["seeds"]:
        pairs[s, "a", "scaled"]["position"] = 0.98
        pairs[s, "b", "scaled"]["position"] = 0.94
    result = compare(pairs, plan["seeds"], levels, "scaled", "ekf", plan)
    assert result["inference"]["ci95"] == pytest.approx([-0.04, -0.04])
    assert result["inference"]["practical"]
    assert not inference([-0.005] * 3, plan)["practical"]
    assert not inference([-0.01, 0.01, 0.02], plan)["lower"]
    pairs[2, "a", "scaled"] = None
    assert compare(pairs, plan["seeds"], levels, "scaled", "ekf", plan) == dict(
        pairs=5, planned=6, inference=None
    )
    with pytest.raises(ValueError):
        inference([0.0, 0.0], plan)


def test_incomplete_or_tampered(tmp_path):
    with pytest.raises(ValueError):
        stats([dict(t=2)], {}, dict(frames=1), "ekf")
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match="方案版本"):
        summarize(tmp_path, tmp_path)
