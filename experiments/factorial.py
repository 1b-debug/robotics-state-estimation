"""开发集分层试验，逐任务原子提交。"""

from itertools import product
from pathlib import Path
import json
import sys
import numpy as np
from . import checkpoint as cp
from .planar import scenario, replay
from .pilot import summarize

METHODS = ("ekf", "fixed2", "fixed4", "search", "scaled")
FACTORS = {
    "platform": ("diff", "car"),
    "hard": (False, True),
    "repeated": (False, True),
    "turn": (0.25, 1.0),
    "noise_scale": (1.0, 2.0),
}


def jobs(seed, methods=METHODS):
    rng = np.random.default_rng([seed, 996])
    for levels in product(*FACTORS.values()):
        conditions = dict(zip(FACTORS, levels))
        for m in rng.permutation(methods):
            yield dict(**conditions, seed=seed, method=str(m))


def fingerprint(inputs):
    x, P, frames, truth = inputs
    observations = [
        [
            float(f.v),
            float(f.w),
            f.landmark.tolist(),
            None if f.z is None else f.z.tolist(),
            f.noise_scale,
        ]
        for f in frames
    ]
    return cp.digest(cp.encode([x.tolist(), P.tolist(), observations, truth.tolist()]))


def compute(job, n):
    params = job.copy()
    method = params.pop("method")
    inputs = scenario(n=n, **params)
    source = fingerprint(inputs)
    rows = []
    try:
        for row in replay(method, params["seed"], inputs):
            cp.encode(row)
            rows.append(row)
        stats = summarize(rows)
        stats["us_mean"] = float(np.mean([x["us"] for x in rows]))
        return dict(source=source, rows=rows, summary=stats)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return dict(source=source, rows=rows, failure=str(exc), failed_after=len(rows))


def run(seed, path):
    if seed not in (61, 62, 63):
        raise ValueError("该命令仅限开发种子")
    return cp.run(
        path,
        dict(purpose="factorial-dev01", steps=50),
        jobs(seed),
        lambda j: compute(j, 50),
    )


if __name__ == "__main__":
    print(json.dumps(run(int(sys.argv[1]), Path(sys.argv[2]))))
