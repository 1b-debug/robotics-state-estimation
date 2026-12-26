import numpy as np
import pytest
from numpy.testing import assert_allclose
from experiments import study as s
from experiments.recalibration import example
from experiments.factorial import compute
from robotics_estimation import update


def test_reference_and_affine_limit():
    assert all(t["passed"] for t in example().values())
    H = np.array([[1.2, 0.7]])
    x = np.array([2.0, 1.0])
    P = np.array([[2.0, 0.4], [0.4, 1.0]])
    for derivative in (lambda u: H, None):
        y, C, nis, status = s.correct(x, P, [1.0], lambda u: H @ u, [[0.2]], derivative)
        a, B, n, _ = update(x, P, [1.0], H, [[0.2]])
        assert_allclose(y, a)
        assert_allclose(C, B)
        assert_allclose(nis, n)
        assert status == "accepted"


def test_frozen_entry_rejects_bad_hash(tmp_path):
    p = tmp_path / "plan.json"
    p.write_text("{}")
    with pytest.raises(ValueError, match="摘要"):
        s.launch(p, "0" * 64, "random1", tmp_path / "absent.sqlite")
    assert not (tmp_path / "absent.sqlite").exists()


def test_all_methods_on_development_fixtures():
    assert len(s.PLANAR) == len(set(s.PLANAR)) == 14
    for m in s.PLANAR:
        d = compute(dict(seed=61, method=m, platform="car", hard=True), 8)
        assert "summary" in d
    raw = (np.array([0.0, 0.1]), np.array([0x685A, 0x686F]), np.array([2.4, 3.8]))
    for m in s.COMMON:
        d = s.range_trial(m, (raw, (np.ones(2, bool), np.zeros((2, 3))), {}))
        assert "summary" in d
    records = s.scalar(61)["rows"]
    assert len(records) == 1920
    assert not any("failure" in r for r in records)
    assert (
        max(abs(r["estimate"] - records[0]["estimate"]) for r in records[:10]) < 1e-12
    )
