import os
import numpy as np
import pytest
import robotics_estimation as e


@pytest.mark.parametrize("gate", [-1, np.nan])
def test_ekf_missing_invalid_gate(gate):
    with pytest.raises(ValueError):
        e.ekf_update(np.zeros(1), np.eye(1), None, lambda x: x, np.eye(1), gate=gate)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("backend", ["numpy", "cpp"])
def test_backends(backend):
    if backend == "cpp" and not os.getenv("ROBOTICS_ESTIMATION_LIB"):
        pytest.skip("No compiled library")
    rng = np.random.default_rng(531)
    for n, m in [(1, 1), (4, 2), (6, 3), (9, 4)]:
        x = rng.normal(size=n)
        B = rng.normal(size=(n, n))
        P = B @ B.T + np.eye(n)
        H = rng.normal(size=(m, n))
        z = rng.normal(size=m)
        F = np.eye(n) + 0.03 * B
        Q = np.eye(n) * 0.05
        R = np.eye(m) * 0.2
        u, V = e.predict(x, P, F, Q, backend)
        close(u, F @ x)
        close(V, F @ P @ F.T + Q)
        fit, C, nis, ok = e.update(u, V, z, H, R, backend=backend)
        assert ok
        # Information-form reference independent of Joseph update.
        precision = np.linalg.inv(V) + H.T @ np.linalg.solve(R, H)
        close(C, np.linalg.inv(precision))
        close(
            fit,
            np.linalg.solve(
                precision, np.linalg.solve(V, u) + H.T @ np.linalg.solve(R, z)
            ),
        )
        d = z - H @ u
        close(nis, d @ np.linalg.solve(H @ V @ H.T + R, d))
        rejected = e.update(u, V, z, H, R, gate=0, backend=backend)
        assert not rejected[-1]
        close(rejected[0], u)
        close(rejected[1], V)
        for method in (e.ekf_predict, e.ukf_predict):
            a, b = method(x, P, lambda state: F @ state, Q)
            np.testing.assert_allclose(a, u, atol=1e-8)
            np.testing.assert_allclose(b, V, atol=1e-8)
        for method in (e.ekf_update, e.ukf_update):
            a, b, _, _ = method(u, V, z, lambda state: H @ state, R)
            np.testing.assert_allclose(a, fit, atol=1e-8)
            np.testing.assert_allclose(b, C, atol=1e-8)
    for scale in [1e-15, 1e-12]:
        fit, C, _, _ = e.update(
            [0], [[1]], [2, 2], [[1], [1]], np.eye(2) * scale, backend=backend
        )
        assert np.isfinite(fit).all() and C[0, 0] >= -1e-12
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        e.update([0], [[0]], [0], [[1]], [[0]], backend=backend)


def test_angles_and_jacobian():
    for method in (e.ekf_update, e.ukf_update):
        x, P, nis, ok = method(
            [np.pi - 0.01],
            [[0.01]],
            [-np.pi + 0.01],
            lambda x: x,
            [[0.01]],
            angles=(0,),
        )
        close(x, [np.pi])
        assert ok and nis < 0.1
    np.testing.assert_allclose(
        e.jacobian(lambda x: np.sin(x), np.array([2.0])), [[np.cos(2.0)]], atol=1e-7
    )


def test_invalid_and_missing():
    for v in (np.nan, np.inf, -1):
        with pytest.raises(ValueError):
            e.predict([0], [[v]], [[1]], [[1]])
    assert e.update([1], [[1]], None, [[1]], [[1]])[2:] == (None, False)
    with pytest.raises(ValueError):
        e.update([0], [[1]], [0], [[1]], [[1]], gate=-1)


def test_noise():
    for mode in ("F", "I", "Q", "QI"):
        model = e.AdaptiveNoise(mode)
        assert model.scale(1) == 1
        model.observe(None, 1)
        assert model.scale(None) == 1
        model.observe(1000, 1)
        assert 1 <= model.scale(0) <= 8
        if mode == "F":
            assert model.scale(0) == 1
        for _ in range(8):
            model.observe(1, 1)
        assert model.scale(1) == 1


def test_particles():
    errors = []
    for seed in range(16):
        rng = np.random.default_rng(seed)
        pts = rng.normal(size=(10000, 1))
        x, w, ess = e.particle_update(
            pts, np.ones(len(pts)), -0.5 * (pts[:, 0] - 1) ** 2, rng
        )
        errors.append(abs((w @ x)[0] - 0.5))
        assert ess > 0
    assert np.mean(errors) < 0.03
    x, w, ess = e.particle_update(
        np.arange(10)[:, None], np.ones(10), [-1e6] * 9 + [0], rng
    )
    close(w, 0.1)
    close(x, 9)
    assert ess == 1
    with pytest.raises(ValueError):
        e.particle_update(x, np.zeros(10), np.zeros(10), rng)


def test_offline():
    x, P = e.smooth([[1], [2]], [[[1]], [[0.5]]], [[[1]]], [[[1]]])
    close(x, [[1.5], [2]])
    close(P, [[[0.625]], [[0.5]]])
    close(e.smooth([[2]], [[[1]]], [], [])[0], [[2]])
