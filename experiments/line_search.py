"""在仓库根目录执行 python -m experiments.line_search。"""

import json
import numpy as np
from robotics_estimation import descent, ekf_update, iterated
from .arctan import X, P, Z, R, derivative, integrate


def square():
    def h(u):
        return -(u**2)

    def dh(u):
        return np.diag(-2 * u)

    x = np.array([0.1])
    z = np.array([-1.0])
    r = np.array([[0.1]])

    def full(variance):
        return float(ekf_update(x, P, z, h, np.array([[variance]]), dh)[0][0])

    def fit(k):
        return descent.update(x, P, z, h, r, dh, max_iter=k)

    a = fit(1)
    b = fit(3)
    m = full(0.1)
    refs = {
        "prior": (a.costs[0], 4.90, 0.01),
        "full": (m, 1.51, 0.01),
        "full_cost": (0.5 * ((m - 0.1) ** 2 + 10 * (1 - m**2) ** 2), 9.36, 0.01),
        "half": (float(a.mean[0]), 0.807, 0.001),
        "half_cost": (a.costs[-1], 0.860, 0.001),
        "three": (float(b.mean[0]), 0.978, 0.001),
        "three_cost": (b.costs[-1], 0.395, 0.001),
        "less_noise": (full(0.01), 4.01, 0.01),
    }
    rows = {
        k: dict(value=y, delta=y - v, tolerance=tol, passed=abs(y - v) <= tol)
        for k, (y, v, tol) in refs.items()
    }
    return dict(
        items=rows,
        costs=b.costs,
        steps=b.steps,
        model_calls=b.model_calls,
        jacobian_calls=b.jacobian_calls,
        passed=all(t["passed"] for t in rows.values())
        and b.steps == (0.5, 1.0, 1.0)
        and bool(np.all(np.diff(b.costs) < 0)),
    )


def arctan():
    args = X, P, Z, np.arctan, R, derivative
    b = descent.update(*args, max_iter=12, atol=1e-10)
    a = iterated.update(*args, max_iter=6, atol=None)
    m, v = float(b.mean[0]), float(b.covariance[0, 0])
    lo, hi = 0.0, 0.01
    for _ in range(60):
        t = (lo + hi) / 2
        if t - 2.75 + 1e4 * np.arctan(t) / (1 + t * t) > 0:
            hi = t
        else:
            lo = t
    k1, k2 = integrate(1, 20000, m, v), integrate(2, 80000, m, v)
    plain = float(a.mean[0])
    plain_cost = float(0.5 * ((plain - 2.75) ** 2 + 1e4 * np.arctan(plain) ** 2))
    return dict(
        mean=m,
        variance=v,
        root=t,
        costs=b.costs,
        steps=b.steps,
        model_calls=b.model_calls,
        jacobian_calls=b.jacobian_calls,
        reason=b.reason,
        kl=[k1, k2],
        plain_6_mean=plain,
        plain_6_cost=plain_cost,
        plain_6_calls=6,
        passed=bool(
            abs(m - t) <= 1e-7
            and len(b.steps) > 0
            and np.all(np.diff(b.costs) < 0)
            and abs(k1 - k2) < 1e-8
            and 1e-7 <= k2 < 1e-5
        ),
    )


if __name__ == "__main__":
    print(json.dumps(dict(square=square(), arctan=arctan()), indent=2, allow_nan=False))
