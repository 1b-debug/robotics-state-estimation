"""单类 UWB 异步三维定位。估计函数不接收参考位置。"""

import sys
import time
import json
from .recalibration import correct as recalibrate
from pathlib import Path
from collections import Counter
import numpy as np
from robotics_estimation import descent, iterated, update
from .roboloc import ANCHORS, Dataset, DEVELOPMENT

METHODS = ("ekf", "endpoint1", "fixed2", "search", "scaled")


def propagate(x, P, dt):
    if dt < 0 or not np.isfinite(dt):
        raise ValueError("时间步无效")
    F = np.eye(6)
    F[:3, 3:] = dt * np.eye(3)
    Q = 0.5 * np.kron([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], np.eye(3))
    return F @ x, F @ P @ F.T + Q


def functions(anchor):
    def h(x):
        return np.array([np.linalg.norm(x[:3] - anchor)])

    def dh(x):
        diff = x[:3] - anchor
        r = np.linalg.norm(diff)
        if r < 1e-10:
            raise ValueError("测距雅可比在锚点未定义")
        return np.r_[diff / r, np.zeros(3)][None, :]

    return h, dh


def track(method, observations):
    if method not in (*METHODS, "recal", "retain", "endpoint3", "fixed3", "fixed4"):
        raise ValueError(method)
    x = np.r_[np.mean(list(ANCHORS.values()), axis=0), np.zeros(3)]
    P = np.diag([2.0] * 3 + [0.5] * 3) ** 2
    R = np.array([[0.2**2]])
    t, ids, ranges = observations
    prev = t[0]
    for k, (stamp, key, value) in enumerate(zip(t, ids, ranges, strict=True)):
        start = time.perf_counter_ns()
        x, P = propagate(x, P, stamp - prev)
        prev = stamp
        h, dh = functions(ANCHORS[key])
        args = x, P, np.array([value]), h, R, dh
        if method in ("recal", "retain"):
            x, P, nis, reason = recalibrate(*args, withdraw=method == "recal")
            calls, jacs = 1, 2
        elif method == "ekf" or method.startswith(("fixed", "endpoint")):
            r = iterated.update(
                *args, max_iter=1 if method == "ekf" else int(method[-1]), atol=None
            )
            calls = jacs = r.iterations
            C = r.covariance
            if method.startswith("endpoint"):
                H = dh(r.mean)
                C = update(x, P, H @ x, H, R)[1]
                jacs += 1
        else:
            r = descent.update(
                *args, max_calls=4, scaled_tol=0.05 if method == "scaled" else None
            )
            C = r.covariance
            calls, jacs = r.model_calls, r.jacobian_calls
        if method not in ("recal", "retain"):
            x, P, nis, reason = r.mean, C, r.prior_nis, r.reason
        elapsed = (time.perf_counter_ns() - start) / 1000
        yield dict(
            k=k,
            t=float(stamp),
            anchor=hex(key),
            position=x[:3].tolist(),
            cov=P[:3, :3].tolist(),
            nis=nis,
            calls=calls,
            jacobians=jacs,
            us=elapsed,
            reason=reason,
        )


def evaluate(rows, reference):
    valid, truth = reference
    estimates = np.asarray([v["position"] for v in rows])
    errors = (estimates - truth)[valid]
    d = np.linalg.norm(errors, axis=1)
    return dict(
        rmse=float(np.sqrt(np.mean(d**2))),
        xy=float(np.sqrt(np.mean(np.sum(errors[:, :2] ** 2, axis=1)))),
        z=float(np.sqrt(np.mean(errors[:, 2] ** 2))),
        p95=float(np.quantile(d, 0.95)),
        max=float(d.max()),
        counts=dict(Counter(r["reason"] for r in rows)),
        calls=sum(v["calls"] for v in rows),
        jacobians=sum(v["jacobians"] for v in rows),
        us=float(np.mean([v["us"] for v in rows])),
    )


def study(folder, take, out):
    if take not in DEVELOPMENT:
        raise ValueError("非开发序列")
    obs, ref, info = Dataset(folder).load(take)
    results = {}
    with Path(out).open("x", encoding="utf8") as f:
        for method in METHODS:
            rows = []
            try:
                for row in track(method, obs):
                    print(
                        json.dumps(dict(method=method, **row), allow_nan=False), file=f
                    )
                    rows.append(row)
                results[method] = evaluate(rows, ref)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
                results[method] = dict(failure=str(e), steps=len(rows))
    return dict(take=take, coverage=info, results=results)


if __name__ == "__main__":
    print(json.dumps(study(*sys.argv[1:]), allow_nan=False))
