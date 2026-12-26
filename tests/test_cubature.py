import numpy as np
import pytest
from numpy.testing import assert_allclose
from robotics_estimation import cubature as ck


def test_correlated_linear_oracle():
    x = np.array([0.2, -1.3])
    P = np.array([[2.0, 0.7], [0.7, 1.0]])
    F = np.array([[1.0, 0.2], [0.0, 1.0]])
    Q = np.diag([0.03, 0.01])
    H = np.array([[1.0, 2.0], [-0.5, 0.3]])
    R = np.array([[0.4, 0.06], [0.06, 0.1]])
    z = np.array([0.7, -0.9])
    y = F @ x
    V = F @ P @ F.T + Q
    e = z - H @ y
    S = H @ V @ H.T + R
    K = V @ H.T @ np.linalg.inv(S)
    for square in [False, True]:
        factor = np.linalg.cholesky if square else lambda a: a
        pred, upd = (ck.sr_predict, ck.sr_update) if square else (ck.predict, ck.update)
        a, B = pred(x, factor(P), lambda u: F @ u, factor(Q))
        assert_allclose(a, y)
        assert_allclose(B @ B.T if square else B, V)
        b, C, nis, ok = upd(a, B, z, lambda u: H @ u, factor(R))
        assert ok
        assert_allclose(b, y + K @ e)
        assert_allclose(C @ C.T if square else C, V - K @ S @ K.T)
        assert_allclose(nis, e @ np.linalg.solve(S, e))


def test_bearing_wrap_and_rejection():
    x = np.array([np.pi - 0.01])
    p = np.array([[0.04]])

    def h(a):
        return (a + np.pi) % (2 * np.pi) - np.pi

    b, C, nis, ok = ck.update(
        x, p, [-np.pi + 0.02], h, [[0.01]], angles=(0,), state_angles=(0,)
    )
    assert ok
    assert_allclose(b, [-np.pi + 0.014])
    assert_allclose(C, [[0.008]])
    assert_allclose(nis, 0.03**2 / 0.05)
    for z in [None, [0.0]]:
        a, B, _, ok = ck.sr_update(x, [[0.2]], z, h, [[0.1]], gate=0.1, angles=(0,))
        assert not ok
        assert_allclose(a, x)
        assert_allclose(B, [[0.2]])


def test_cubature_third_moment():
    x, _ = ck.predict([2.0], [[0.5]], lambda u: u**3, [[0.0]])
    assert_allclose(x, [11.0])


def test_decomposition_failures():
    with pytest.raises(np.linalg.LinAlgError):
        ck.predict([1.0], [[0.0]], lambda u: u, [[1.0]])
    with pytest.raises(ValueError, match="下三角"):
        ck.sr_predict([1.0, 0.0], [[1.0, 1.0], [0.0, 1.0]], lambda u: u, np.eye(2))
    with pytest.raises(ValueError, match="圆均值"):
        ck.sr_predict([0.0], [[np.pi / 2]], lambda u: u, [[0.01]], state_angles=(0,))


def test_nonlinear_sequence():
    x = a = np.array([1.0, 0.1])
    L = np.array([[0.2, 0.0], [0.02, 0.01]])
    P = L @ L.T
    q = np.diag([1e-5, 1e-6])

    def f(u):
        return np.array([u[0] + 0.01 * np.sin(u[1]), 0.998 * u[1]])

    def h(u):
        return np.array([np.hypot(*u)])

    for k in range(250):
        z = [1 + 0.01 * np.cos(k)]
        x, P = ck.predict(x, P, f, q @ q.T)
        a, L = ck.sr_predict(a, L, f, q)
        x, P, _, _ = ck.update(x, P, z, h, [[1e-4]])
        a, L, _, _ = ck.sr_update(a, L, z, h, [[0.01]])
        assert_allclose(x, a, atol=1e-10)
        assert_allclose(P, L @ L.T, atol=1e-12)
        assert np.all(np.diag(L) > 0)
