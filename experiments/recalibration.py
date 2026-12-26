"""Jiang 等 (2026)，式 22、23 与图 2 的固定增益再校准对照。"""

import json
import numpy as np
from robotics_estimation import _array, _cov, _state, _wrap
from robotics_estimation.cubature import _points


def correct(x, P, z, h, R, dh=None, *, angles=(), state_angles=(), withdraw=True):
    x, P = _state(x, P)
    if z is None:
        return x, P, None, "missing"
    z = _array(z)
    if z.ndim != 1:
        raise ValueError("观测应为向量")
    R = _cov(R, len(z))
    L = np.linalg.cholesky(P)
    if dh is None:
        y, X, Y = _points(x, L, h, angles)
    else:
        y = _array(h(x), z.shape)
        X = L
        Y = _array(dh(x), (len(z), len(x))) @ L
    innovation = _wrap(z - _array(y, z.shape), angles)
    V = Y @ Y.T + R
    np.linalg.cholesky(V)
    K = np.linalg.solve(V, Y @ X.T).T
    nis = float(innovation @ np.linalg.solve(V, innovation))
    a = _wrap(x + K @ innovation, state_angles)
    if dh is None:
        _, X, Y = _points(a, L, h, angles)
    else:
        Y = _array(dh(a), (len(z), len(x))) @ L
    # 使用确已作用于均值的 K。展开残差乘积即原文式 23。
    D = X - K @ Y
    C = _cov(D @ D.T + K @ R @ K.T, len(x))
    if withdraw and np.trace(C) > np.trace(P):
        return x, P, nis, "withdrawn"
    return a, C, nis, "accepted"


def example():
    def h(x):
        return x**3 / 3 - x**2 / 8 - x + 1.5383

    def dh(x):
        return np.diag(x * x - x / 4 - 1)

    data = {}
    for method, fn in [("ekf", dh), ("ckf", None)]:
        args = [0.0], [[2.25]], [0.0], h, [[0.0001]], fn
        a, C, _, _ = correct(*args, withdraw=False)
        b, B, _, status = correct(*args)
        K = -2.25 / 2.2501
        q = -K * 1.5383
        variance = (1 - K * (q * q - q / 4 - 1)) ** 2 * 2.25 + K * K * 0.0001
        sd = float(np.sqrt(C[0, 0]))
        ok = abs(C[0, 0] - variance) <= 1e-10 if fn else abs(sd - 144) <= 1
        data[method] = dict(
            mean=float(a[0]),
            variance=float(C[0, 0]),
            sd=sd,
            status=status,
            passed=bool(ok and status == "withdrawn" and b[0] == 0 and B[0, 0] == 2.25),
        )
    return data


if __name__ == "__main__":
    print(json.dumps(example()))
