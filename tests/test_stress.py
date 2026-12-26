"""仅验证数值性质，不能据此推断轨迹精度。"""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from robotics_estimation import (
    cubature,
    particle_update,
    ukf_predict,
    ukf_update,
    iterated,
    descent,
)


def test_long_ill_conditioned_linear_information_oracle():
    # 观测同一静态向量。对角信息精度可解析地逐次累加。
    start = np.array([0.5, 2.0])
    x = start.copy()
    prior = np.array([1.0, 1e-14])
    L = np.diag(np.sqrt(prior))
    y = np.array([1.0, 1.9])
    noise = np.array([0.2, 1e-9])
    Lr = np.diag(np.sqrt(noise))
    count = 0
    for k in range(4096):
        missing = k % 11 == 0
        x, L, _, ok = cubature.sr_update(x, L, None if missing else y, lambda u: u, Lr)
        assert ok != missing
        count += int(ok)
        if k % 256 == 0 or k == 4095:
            var = 1 / (1 / prior + count / noise)
            mean = var * (start / prior + count * y / noise)
            assert_allclose(x, mean, atol=1e-8, rtol=1e-8)
            assert_allclose(np.diag(L @ L.T), var, rtol=1e-6, atol=1e-22)
            assert np.all(np.diag(L) > 0)


def test_ukf_angle_crossing_and_ambiguity():
    x, P = ukf_predict(
        [np.pi - 0.02],
        [[0.01]],
        lambda a: (a + 0.05 + np.pi) % (2 * np.pi) - np.pi,
        [[0.001]],
        state_angles=(0,),
    )
    assert_allclose(x, [-np.pi + 0.03])
    assert_allclose(P, [[0.011]])
    with pytest.raises(ValueError, match="圆均值"):
        ukf_predict([0.0], [[np.pi**2 / 2]], lambda a: a, [[0.1]], state_angles=(0,))
    with pytest.raises(ValueError):
        ukf_predict([0.0], [[1.0]], lambda a: [1.0, 2.0], np.eye(2))


@pytest.mark.parametrize(
    "method", [ukf_update, cubature.update, iterated.update, descent.update]
)
def test_negative_measurement_covariance(method):
    kwargs = {"dh": lambda u: np.eye(1)} if method is descent.update else {}
    with pytest.raises(ValueError):
        method([0.0], [[1.0]], [1.0], lambda u: u, [[-0.1]], **kwargs)


def test_particle_collapse_and_weight_rescaling():
    rng = np.random.default_rng(103)
    points = np.arange(64.0)[:, None]
    likelihood = np.full(64, -1e5)
    likelihood[17] = 0.0
    with np.errstate(over="raise"):
        a, w, ess = particle_update(points, np.full(64, 1e308), likelihood, rng)
    assert ess == 1
    assert np.all(a == 17) and np.all(w == 1 / 64)
    with pytest.raises(ValueError):
        particle_update(points, np.zeros(64), likelihood, rng)
