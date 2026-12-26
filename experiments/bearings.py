"""Skoglund 等 (2015) IV.B 两站测角对照。"""

import json
import sys
from pathlib import Path
import numpy as np
from robotics_estimation import ekf_update, descent

STATIONS = np.array([[0.0, 0.0], [1.5, 0.0]])
P0 = np.eye(2) * 0.1
R = np.eye(2) * np.pi**2 * 1e-5
START = np.array([1.5, 1.5])


def observe(x):
    dx, dy = (x - STATIONS).T
    if np.any((dx == 0) & (dy == 0)):
        raise ValueError("位于测站，方位未定义")
    return np.arctan2(dy, dx)


def derivative(x):
    dx, dy = (x - STATIONS).T
    return np.column_stack((-dy, dx)) / (dx * dx + dy * dy)[:, None]


def correct(x, P, z, k):
    if k == 1:
        a, C, *_ = ekf_update(x, P, z, observe, R, derivative, angles=(0, 1))
        return a, C, "ekf", 1, 1
    fit = descent.update(
        x, P, z, observe, R, derivative, angles=(0, 1), max_iter=k, atol=1e-10
    )
    return fit.mean, fit.covariance, fit.reason, fit.model_calls, fit.jacobian_calls


def stationary():
    rows = []
    for k in [1, 5]:
        a, C, status, c, j = correct(np.array([0.5, 0.1]), 2 * P0, observe(START), k)
        e = a - START
        rows.append(
            dict(
                position=a.tolist(),
                covariance=C.tolist(),
                distance=float(np.linalg.norm(e)),
                mahalanobis2=float(e @ np.linalg.solve(C, e)),
                calls=c,
                jacobians=j,
                status=status,
            )
        )
    return dict(
        rows=rows,
        passed=rows[1]["distance"] < rows[0]["distance"]
        and rows[1]["mahalanobis2"] <= 4,
    )


def trial(seed, sink):
    rng = np.random.default_rng(seed)
    truth = START + np.cumsum(rng.normal(size=(20, 2)) * np.sqrt(0.1), axis=0)
    z = np.array([observe(a) for a in truth]) + np.sqrt(R[0, 0]) * rng.normal(
        size=(20, 2)
    )
    rms = []
    for k in [1, 10]:
        x, P = START.copy(), P0.copy()
        errors = []
        for t, (target, y) in enumerate(zip(truth, z)):
            x, P, status, c, j = correct(x, P + P0, y, k)
            err = float(np.linalg.norm(x - target))
            errors.append(err)
            row = dict(
                seed=seed,
                t=t + 1,
                limit=k,
                truth=target.tolist(),
                z=y.tolist(),
                x=x.tolist(),
                error=err,
                status=status,
                model_calls=c,
                jacobian_calls=j,
            )
            print(json.dumps(row, allow_nan=False), file=sink)
        rms.append(float(np.sqrt(np.mean(np.square(errors)))))
    return rms


def study(path):
    with Path(path).open("x", encoding="utf8") as f:
        values = np.array([trial(i, f) for i in range(4100, 4200)])
    groups = values.reshape(10, 10, 2).mean(axis=1)
    diff = values[:, 1] - values[:, 0]
    boot = np.random.default_rng(991).choice(diff, (5000, 100)).mean(axis=1)
    ci = np.quantile(boot, [0.025, 0.975])
    first = groups[0]
    static = stationary()
    return dict(
        static=static,
        groups=groups.tolist(),
        table_abs_delta=np.abs(first - [0.45, 0.19]).tolist(),
        table_match=bool(np.all(np.abs(first - [0.45, 0.19]) <= 0.05)),
        table_order=bool(first[1] < first[0]),
        all_means=values.mean(axis=0).tolist(),
        mean_difference=float(diff.mean()),
        ci95=ci.tolist(),
        improved=int((diff < 0).sum()),
        method_match=bool(static["passed"] and ci[1] < 0),
    )


if __name__ == "__main__":
    print(json.dumps(study(sys.argv[1]), indent=2, allow_nan=False))
