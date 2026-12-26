import numpy as np
from numpy.testing import assert_allclose
import pytest
from robotics_estimation import ekf_update, iterated


def test_no_repeated_information():
    res = iterated.update(
        [0.0], [[1.0]], [2.0], lambda a: a, [[1.0]], max_iter=12, atol=None
    )
    assert res.iterations == 12 and res.reason == "limit" and res.accepted
    assert_allclose(res.mean, [1.0])
    assert_allclose(res.covariance, [[0.5]])
    assert_allclose(res.prior_nis, 2.0)


def test_first_step_and_map_stationarity():
    args = (
        np.array([1.0]),
        np.eye(1),
        np.array([4.0]),
        lambda a: a**2,
        np.array([[0.1]]),
    )
    base = ekf_update(*args)
    single = iterated.update(*args, max_iter=1)
    assert_allclose(single.mean, base[0])
    assert_allclose(single.covariance, base[1])
    res = iterated.update(*args, max_iter=20, atol=1e-11)
    assert res.reason == "converged"
    assert_allclose(res.prior_nis, base[2])
    x = res.mean[0]
    assert abs(x - 1 + 20 * x * (x * x - 4)) < 1e-8


def test_angle_branch():
    def h(a):
        return (a + np.pi) % (2 * np.pi) - np.pi

    res = iterated.update(
        [np.pi - 0.01],
        [[0.04]],
        [-np.pi + 0.02],
        h,
        [[0.01]],
        angles=(0,),
        state_angles=(0,),
    )
    assert res.reason == "converged"
    assert_allclose(res.mean, [-np.pi + 0.014])
    assert_allclose(res.covariance, [[0.008]])


def test_missing_gate_and_invalid_budget():
    for z, reason in [(None, "missing"), ([10.0], "rejected")]:
        res = iterated.update([0.0], [[1.0]], z, lambda a: a, [[0.1]], gate=4.0)
        assert not res.accepted and res.reason == reason
        assert_allclose(res.covariance, [[1.0]])
    with pytest.raises(ValueError):
        iterated.update([0.0], [[1.0]], None, lambda a: a, [[1.0]], max_iter=0)
