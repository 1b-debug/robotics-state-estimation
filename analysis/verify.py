"""从原始轨迹独立复算。仅读取签收的 SQLite 批次，不导入估计器。"""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import product
from pathlib import Path

import numpy as np

PLAN_HASH = "da519cc170a7f55edd520ed38c22508a1b10452508007a5e2e8722148ec11f97"


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def plan_at(root):
    path = root / "plan.json"
    require(sha(path) == PLAN_HASH, "方案版本不匹配")
    return load(path)


def stats(rows, summary, plan, method):
    n = plan["frames"]
    require([r["t"] for r in rows] == list(range(n)), "轨迹缺帧或顺序错误")
    missing = set(plan["params"]["missing_frames"])
    for r in rows:
        absent = r["t"] in missing
        require(
            (r["status"] == "missing") == absent and (r["calls"] == 0) == absent,
            "缺测计数不一致",
        )
        require((r["nis"] is None) == (absent or method == "pf"), "NIS 可用性错误")
        if method in ("scaled", "search"):
            require(max(r["calls"], r["jacobians"]) <= 4, "调用越界")
    err = np.array([r["estimate"] for r in rows]) - np.array([r["truth"] for r in rows])
    err[:, 2] = np.arctan2(np.sin(err[:, 2]), np.cos(err[:, 2]))
    distance = np.linalg.norm(err[:, :2], axis=1)
    cov = np.array([r["cov"] for r in rows])
    require(np.isfinite(err).all() and np.isfinite(cov).all(), "非有限轨迹")
    require(
        np.allclose(cov, cov.swapaxes(1, 2), atol=1e-12, rtol=1e-10), "协方差不对称"
    )
    valid = np.array([r["nees"] is not None for r in rows])
    for C in cov[~valid]:
        try:
            np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            continue
        raise ValueError("可用协方差意外漏算")
    if valid.any():
        c = np.linalg.cholesky(cov[valid])
        y = np.linalg.solve(c, err[valid, :, None])
        nees = np.sum(y * y, axis=(1, 2))
        require(
            np.allclose(
                nees,
                [r["nees"] for r in rows if r["nees"] is not None],
                rtol=1e-7,
                atol=1e-9,
            ),
            "NEES 复算差异",
        )
    else:
        nees = np.array([])

    def values(k):
        return np.array([r[k] for r in rows if r[k] is not None])

    t = values("us")
    ni = values("nis")
    ess = values("ess")
    require(
        np.allclose(distance, values("position"), atol=1e-12, rtol=1e-10),
        "位置误差不一致",
    )
    require(
        np.allclose(err[:, 2], values("heading"), atol=1e-12, rtol=1e-10),
        "角度分支不一致",
    )
    result = dict(
        position=float(np.sqrt(np.mean(distance**2))),
        heading=float(np.sqrt(np.mean(err[:, 2] ** 2))),
        max_m=float(distance.max()),
        p95_m=float(np.quantile(distance, 0.95)),
        calls=int(values("calls").sum()),
        jacobians=int(values("jacobians").sum()),
        invalid_nees=int((~valid).sum()),
        status=dict(Counter(r["status"] for r in rows)),
        us_mean=float(t.mean()),
        us_median=float(np.median(t)),
        us95=float(np.quantile(t, 0.95)),
        nis=float(ni.mean()) if ni.size else None,
        nees=float(nees.mean()) if nees.size else None,
    )
    for k, v in result.items():
        if isinstance(v, float):
            require(np.isclose(v, summary[k], rtol=1e-8, atol=1e-11), f"汇总不一致 {k}")
        else:
            require(v == summary[k], f"汇总不一致 {k}")
    result.update(
        bias=err.mean(axis=0).tolist(),
        diverged=bool(
            np.any(
                np.convolve((distance > 5).astype(int), np.ones(5), mode="valid") >= 5
            )
        ),
        nees_hits=int((nees <= 7.81473).sum()),
        nis_hits=int((ni <= 5.99146).sum()),
        frames=n,
        nees_count=len(nees),
        nis_count=len(ni),
    )
    return result, dict(
        time_us=t.tolist(),
        nees=nees.tolist(),
        nis=ni.tolist(),
        ess=ess.tolist(),
        distance=distance.tolist(),
    )


def failed_trial(job, trial):
    rows = trial.get("rows", [])
    require(len(rows) == trial.get("failed_after", len(rows)), "失败前帧数不匹配")
    distance = []
    for i, row in enumerate(rows):
        require(row["t"] == i, "失败前轨迹缺帧")
        d = float(np.linalg.norm(np.subtract(row["estimate"][:2], row["truth"][:2])))
        require(
            np.isfinite(d) and np.isclose(d, row["position"], atol=1e-12, rtol=1e-10),
            "失败前距离错误",
        )
        distance.append(d)
    return dict(
        job=job,
        failure=trial["failure"],
        steps=len(rows),
        diverged=any(min(distance[i : i + 5]) > 5 for i in range(len(rows) - 4)),
        max_m=max(distance, default=None),
    )


def verify(root, seed, plan):
    folder = root / "blocks" / str(seed)
    receipts = sorted(folder.glob("try*/receipt.json"))
    require(receipts, "缺少批次回执")
    rec = load(receipts[-1])
    db = folder / "data.sqlite"
    require(
        rec["exit"] == 0 and rec["plan"] == PLAN_HASH and rec["sha256"] == sha(db),
        "批次未签收或摘要错误",
    )
    factors = plan["factors"]
    expected = {(*v, m) for v in product(*factors.values()) for m in plan["methods"]}
    require(rec["count"] == rec["expected"] == len(expected), "任务数不一致")
    paired = {}
    results = []
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        spec = json.loads(conn.execute("select spec from inputs").fetchone()[0])
        require(
            spec["environment"] == plan["environment"]
            and spec["config"] == dict(block=str(seed), plan=PLAN_HASH),
            "批次输入不一致",
        )
        keys = set(spec["keys"])
        require(len(keys) == len(spec["keys"]) == len(expected), "任务重复")
        for k, p, d in conn.execute("select key,payload,checksum from trials"):
            require(
                hashlib.sha256((k + "\n" + p).encode()).hexdigest() == d,
                "逐项摘要不一致",
            )
            keys.remove(k)
            job = json.loads(k)
            require(job["seed"] == seed, "种子错误")
            group = tuple(job[f] for f in factors)
            expected.remove((*group, job["method"]))
            trial = json.loads(p)["result"]
            require(
                paired.setdefault(group, trial["source"]) == trial["source"],
                "跨方法输入不一致",
            )
            if "failure" in trial:
                results.append(failed_trial(job, trial))
                continue
            summary, series = stats(
                trial["rows"], trial["summary"], plan, job["method"]
            )
            results.append(dict(job=job, summary=summary, series=series))
        require(not keys and not expected, "任务遗漏")
    return dict(
        seed=seed,
        plan=PLAN_HASH,
        source=rec["sha256"],
        cpu_s=rec["cpu_s"],
        wall_s=rec["wall_s"],
        peak_bytes=rec["peak_bytes"],
        trials=results,
    )


def main(root, dest, seeds):
    plan = plan_at(root)
    dest.mkdir(parents=True, exist_ok=True)
    for seed in seeds or plan["seeds"]:
        require(seed in plan["seeds"], "未经登记的种子")
        payload = verify(root, seed, plan)
        target = dest / f"{seed}.json"
        encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False)
        if target.exists():
            require(target.read_text(encoding="utf8") == encoded, "既有复算输出已变化")
        else:
            with target.open("x", encoding="utf8") as f:
                f.write(encoded)
        print(seed, len(payload["trials"]), sha(target), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("seeds", type=int, nargs="*")
    main(**vars(parser.parse_args()))
