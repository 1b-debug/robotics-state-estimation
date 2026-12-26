import numpy as np
import pytest
from analysis.secondary import compare, scalar, supported


def test_time_support_exception():
    t = np.arange(1198, dtype=float)
    xyz = np.ones((len(t), 3))

    def check(t, x, a):
        return t[0], len(x), len(a)

    with pytest.raises(ValueError):
        supported(t, xyz, t, check)
    t[2] = t[1]
    assert supported(t, xyz, t, check) == (3.0, 1195, 1198)
    t[7] = t[6]
    with pytest.raises(ValueError):
        supported(t, xyz, t, check)


def test_secondary_tolerance_and_linear_case():
    r = scalar([51])
    compare(r["ekf@0.0"], r["scaled@0.0"])
    with pytest.raises(ValueError):
        compare({"v": 1.00002}, {"v": 1.0})
    with pytest.raises(ValueError):
        compare({"n": 10}, {"n": 11})
