"""预先登记的试验入口。开发检查与正式数据分开。"""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from . import checkpoint as cp, factorial, ranging, roboloc
from .recalibration import correct
from robotics_estimation import iterated, descent, update

COMMON = (
    "ekf",
    "fixed2",
    "fixed3",
    "fixed4",
    "endpoint1",
    "endpoint3",
    "search",
    "scaled",
    "retain",
    "recal",
)
PLANAR = COMMON + ("ukf", "ckf", "sqrt", "pf")
HELD = ("zigzag3", "zigzag4", "random1", "random2")


def scalar(seed):
    """保持加性噪声、状态和先验不变，连续改变观测曲率。"""
    rng = np.random.default_rng([seed, 441])
    truth = rng.normal(2.75, 1.0, 64)
    errors = rng.normal(0.0, 0.01, len(truth))
    x, P, R = np.array([2.75]), np.eye(1), np.array([[1e-4]])
    rows = []
    for weight in [0.0, 0.5, 1.0]:

        def h(u):
            return (1 - weight) * u + weight * np.arctan(u)

        def dh(u):
            return np.diag((1 - weight) + weight / (1 + u * u))

        for i, (y, z) in enumerate(zip(truth, h(truth) + errors)):
            args = x, P, np.array([z]), h, R, dh
            for m in COMMON:
                try:
                    if m in ("recal", "retain"):
                        a, C, _, status = correct(*args, withdraw=m == "recal")
                    elif m in ("search", "scaled"):
                        r = descent.update(
                            *args,
                            max_calls=4,
                            scaled_tol=0.05 if m == "scaled" else None,
                        )
                        a, C, status = r.mean, r.covariance, r.reason
                    else:
                        r = iterated.update(
                            *args, max_iter=1 if m == "ekf" else int(m[-1]), atol=None
                        )
                        a, C, status = r.mean, r.covariance, r.reason
                        if m.startswith("endpoint"):
                            H = dh(a)
                            C = update(x, P, H @ x, H, R)[1]
                    row = dict(estimate=float(a[0]), var=float(C[0, 0]), status=status)
                    cp.encode(row)
                except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                    row = dict(failure=str(exc))
                rows.append(
                    dict(
                        weight=weight,
                        i=i,
                        truth=float(y),
                        obs=float(z),
                        method=m,
                        **row,
                    )
                )
    return dict(rows=rows)


def range_trial(method, inputs):
    obs, ref, coverage = inputs
    rows = []
    try:
        for row in ranging.track(method, obs):
            cp.encode(row)
            rows.append(row)
        return dict(rows=rows, summary=ranging.evaluate(rows, ref), coverage=coverage)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        return dict(rows=rows, failure=str(exc), coverage=coverage)


def verify(plan_file, sha):
    raw = Path(plan_file).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("方案摘要不匹配")
    plan = json.loads(raw)
    if plan["environment"] != cp.identity() or plan["datasets"] != roboloc.CHECKSUMS:
        raise ValueError("环境或输入发生变化")
    if (
        plan["methods"] != list(PLANAR)
        or plan["held"] != list(HELD)
        or plan["angles"] != "radians"
    ):
        raise ValueError("方法或数据分组发生变化")
    return plan


def launch(plan_file, sha, block, database, folder=None):
    plan = verify(plan_file, sha)
    cfg = dict(plan=sha, block=block)
    if block in HELD:
        source = roboloc.Dataset(folder)
        inputs = source._read(block)
        methods = list(COMMON)
        np.random.default_rng([HELD.index(block), 344]).shuffle(methods)
        return cp.run(database, cfg, methods, lambda m: range_trial(m, inputs))
    if block == "scalar":
        return cp.run(database, cfg, plan["seeds"], scalar)
    seed = int(block)
    if seed not in plan["seeds"]:
        raise ValueError("未登记种子")
    return cp.run(
        database,
        cfg,
        factorial.jobs(seed, PLANAR),
        lambda j: factorial.compute(j, plan["frames"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("plan_file", "sha", "block", "database"):
        parser.add_argument(arg)
    parser.add_argument("--folder")
    args = parser.parse_args()
    print(json.dumps(launch(**vars(args))))
