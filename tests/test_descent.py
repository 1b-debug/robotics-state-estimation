import numpy as np
import pytest
from numpy.testing import assert_allclose
from robotics_estimation import descent


def unit(x):
    return np.eye(len(x))


def test_zero_direction_still_reduces_uncertainty():
    r = descent.update([1.0], [[1.0]], [1.0], lambda x: x, [[1.0]], unit)
    assert r.accepted and r.reason == "converged"
    assert_allclose(r.covariance, [[0.5]])
    assert r.model_calls == r.jacobian_calls == 1


def test_full_step_and_gate():
    args = [1.0], [[1.0]], [2.0], lambda x: x, [[1.0]], unit
    r = descent.update(*args)
    assert_allclose(r.mean, [1.5])
    assert_allclose(r.covariance, [[0.5]])
    assert r.steps == (1.0,)
    reject = descent.update(*args, gate=0.1)
    assert not reject.accepted and reject.reason == "rejected"
    assert reject.prior_nis == 0.5
    assert_allclose(reject.covariance, [[1.0]])
    assert descent.update([1.0], [[1.0]], None, *args[3:]).model_calls == 0


def test_no_descent_or_budget():
    def h(x):
        return -(x**2)

    def H(x):
        return np.diag(-2 * x)

    args = [0.1], [[1.0]], [-1.0], h, [[0.1]], H
    for kw, reason in [({"max_calls": 2}, "budget"), ({"halvings": 0}, "no_descent")]:
        r = descent.update(*args, **kw)
        assert r.reason == reason and not r.accepted and r.model_calls == 2
        assert_allclose(r.mean, [0.1])
        assert_allclose(r.covariance, [[1.0]])
    r = descent.update(*args, max_calls=3)
    assert r.accepted and r.steps == (0.5,) and r.reason == "budget"
    assert_allclose(r.covariance, [[1 / (1 + 40 * r.mean[0] ** 2)]])


def test_scaled_tolerance_independent_of_units():
    def calc(scale):
        return descent.update(
            [0.1 * scale],
            [[scale**2]],
            [-1.0],
            lambda x: -((x / scale) ** 2),
            [[0.1]],
            lambda x: np.diag(-2 * x / scale**2),
            scaled_tol=0.05,
            atol=0,
        )

    r = calc(1.0)
    s = calc(1000.0)
    assert r.reason == s.reason == "scaled" and r.steps == s.steps
    assert_allclose(s.mean / 1000, r.mean)
    assert_allclose(s.covariance / 1e6, r.covariance)


def test_wrapping_and_invalid_inputs():
    r = descent.update(
        [np.pi - 0.01],
        [[1.0]],
        [-np.pi + 0.03],
        lambda x: x,
        [[1.0]],
        unit,
        angles=(0,),
        state_angles=(0,),
    )
    assert_allclose(r.mean, [-np.pi + 0.01])
    assert_allclose(r.prior_nis, 0.0008)
    with pytest.raises(np.linalg.LinAlgError):
        descent.update([1.0], [[0.0]], [2.0], lambda x: x, [[1.0]], unit)
    with pytest.raises(ValueError):
        descent.update([1.0], [[1.0]], [2.0], lambda x: x, [[1.0]], unit, scaled_tol=-1)
