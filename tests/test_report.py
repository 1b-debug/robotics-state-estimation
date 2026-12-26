from pathlib import Path
import json
from itertools import product
import math
from analysis.reproduce import design, read_rows
from analysis.verify import PLAN_HASH
from analysis.verify import failed_trial

ROOT = Path(__file__).resolve().parents[1] / "results" / "planar"


def test_partial_divergence_is_strict_and_consecutive():
    def count(distances):
        rows = [
            dict(t=i, estimate=[v, 0, 0], truth=[0, 0, 0], position=v)
            for i, v in enumerate(distances)
        ]
        return failed_trial({}, dict(failure="test", rows=rows))["diverged"]

    assert count([1] + [6] * 5)
    assert not count([6] * 4)
    assert not count([6] * 4 + [5] + [6] * 4)


def test_reconstruct_main_result_and_counts():
    plan, levels = design()
    report = json.loads((ROOT / "report.json").read_bytes())
    assert report["plan"] == PLAN_HASH
    with (ROOT / "pairs.csv").open(newline="") as f:
        result = read_rows(f, plan, levels)
    assert json.loads(json.dumps(result)) == report["contrasts"]["scaled-ekf"]
    assert len(report["inputs"]) == 32
    assert report["trials"] == 14336
    assert set(report["overall"]) == set(plan["methods"])
    assert len(report["failures"]) == 3
    assert report["overall"]["retain"]["diverged"] == 3
    assert all(f["diverged"] for f in report["failures"])
    assert {v["job"]["method"] for v in report["failures"]} == {"retain"}
    assert len(report["cells"]) == len(levels)
    assert [tuple(c["level"]) for c in report["cells"]] == list(
        product(*plan["factors"].values())
    )
    for m, v in report["overall"].items():
        groups = [c["methods"][m] for c in report["cells"]]
        assert v["total"] == sum(g["total"] for g in groups) == 1024
        assert v["failed"] == sum(g["failed"] for g in groups)
        valid = v["total"] - v["failed"]
        dist = v["frame_distribution"]
        assert dist["distance"]["count"] == valid * 50
        assert dist["nees"]["count"] + v["invalid_nees"] == valid * 50
        if m != "pf":
            assert dist["nis"]["count"] == valid * 44
        else:
            assert dist["nis"] is None and v["invalid_nees"] == 32
        for field in ["position", "heading", "us_mean", "calls"]:
            rebuilt = sum(g[field] * (g["total"] - g["failed"]) for g in groups) / valid
            assert math.isclose(rebuilt, v[field], abs_tol=1e-12)
    for k in ("retain-endpoint1", "recal-retain"):
        assert report["contrasts"][k] == {
            "pairs": 1021,
            "planned": 1024,
            "inference": None,
        }
