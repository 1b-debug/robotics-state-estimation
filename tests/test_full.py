import pytest
from analysis.full import collect, design
from experiments import checkpoint as cp


def test_invalid_method_and_cross_input_are_rejected(tmp_path):
    plan, levels = design()
    plan["methods"] = ["ekf", "scaled"]
    jobs = [
        dict(zip(plan["factors"], levels[0]), method=m, seed=51)
        for m in plan["methods"]
    ]
    p = tmp_path / "invalid.sqlite"
    cp.run(p, {}, jobs, lambda j: {"failure": "synthetic", "source": j["method"]})
    with pytest.raises(ValueError, match="输入不一致"):
        collect(p, 51, plan, levels[:1])
    with pytest.raises(ValueError, match="种子不一致"):
        collect(p, 52, plan, levels[:1])
    with pytest.raises(ValueError, match="任务不一致"):
        collect(p, 51, dict(plan, methods=["ekf"]), levels[:1])


def test_failure_stays_in_denominator(tmp_path):
    plan, levels = design()
    plan["methods"] = ["ekf", "scaled"]
    jobs = [
        dict(zip(plan["factors"], levels[0]), method=m, seed=51)
        for m in plan["methods"]
    ]
    p = tmp_path / "failed.sqlite"
    cp.run(p, {}, jobs, lambda j: {"failure": "synthetic", "source": "one"})
    pairs, failed = collect(p, 51, plan, levels[:1])
    assert len(pairs) == len(failed) == 2 and set(pairs.values()) == {None}
    with pytest.raises(ValueError, match="任务不全"):
        collect(p, 51, plan, levels[:2])
