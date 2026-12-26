"""正式统计。以种子为独立单位，在完整配对后生成区间。"""

import argparse
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import numpy as np
from .verify import PLAN_HASH, load, plan_at, require, sha, verify


def inference(deltas, plan):
    spec = plan["inference"]
    vals = np.asarray(deltas, dtype=float)
    require(
        vals.shape == (len(plan["seeds"]),) and np.isfinite(vals).all(),
        "缺少独立种子或含非有限结果",
    )
    rng = np.random.default_rng(spec["rng"])
    means = rng.choice(vals, (spec["replicates"], len(vals))).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975], method="linear")
    return dict(
        mean=float(vals.mean()),
        median=float(np.median(vals)),
        ci95=[float(lo), float(hi)],
        improved_seeds=int((vals < 0).sum()),
        lower=bool(hi < 0),
        practical=bool(hi < 0 and vals.mean() <= -0.01),
    )


def distribution(samples):
    a = np.asarray(samples, dtype=float)
    if not a.size:
        return None
    return dict(
        count=len(a),
        mean=float(a.mean()),
        median=float(np.median(a)),
        p95=float(np.quantile(a, 0.95)),
        p99=float(np.quantile(a, 0.99)),
        maximum=float(a.max()),
    )


def compare(pairs, seeds, levels, a, b, plan):
    diff = {}
    for seed in seeds:
        for level in levels:
            left = pairs[seed, level, a]
            right = pairs[seed, level, b]
            if left is not None and right is not None:
                diff[seed, level] = left["position"] - right["position"]
    total = len(seeds) * len(levels)
    if len(diff) != total:
        return dict(pairs=len(diff), planned=total, inference=None)
    matrix = np.array([[diff[seed, level] for level in levels] for seed in seeds])
    delta = matrix.mean(axis=1)
    cells = matrix.mean(axis=0)
    worst = int(np.argmax(cells))
    return dict(
        pairs=total,
        per_seed=delta.tolist(),
        mean=float(delta.mean()),
        median_seed=float(np.median(delta)),
        better=int((matrix < 0).sum()),
        worst_level=levels[worst],
        worst_delta=float(cells[worst]),
        inference=inference(delta, plan) if (a, b) == ("scaled", "ekf") else None,
    )


def aggregate(pairs, method, seeds, levels):
    group = [pairs[s, k, method] for s in seeds for k in levels]
    good = [r for r in group if r is not None]
    metrics = {"total": len(group), "failed": len(group) - len(good)}
    if not good:
        return metrics
    for field in ["position", "heading", "calls", "jacobians", "us_mean", "bias"]:
        metrics[field] = np.mean([s[field] for s in good], axis=0).tolist()
    metrics["diverged"] = sum(s["diverged"] for s in good)
    metrics["max_m"] = max(s["max_m"] for s in good)
    metrics["invalid_nees"] = sum(s["invalid_nees"] for s in good)
    statuses = Counter()
    for r in good:
        statuses.update(r["status"])
    metrics["statuses"] = dict(statuses)
    for k in ["nees", "nis"]:
        n = sum(s[k + "_count"] for s in good)
        metrics[k + "_coverage"] = sum(s[k + "_hits"] for s in good) / n if n else None
    return metrics


def include_partial_tracks(report, plan):
    """数值失败前可观察到的发散也要计入。均值仍限于完整轨迹。"""
    cells = {tuple(c["level"]): c["methods"] for c in report["cells"]}
    for trial in report["failures"]:
        job = trial["job"]
        level = tuple(job[f] for f in plan["factors"])
        groups = [report["overall"], cells[level]]
        groups.extend(
            s["results"]
            for s in report.get("strata", [])
            if job[s["factor"]] == s["value"]
        )
        for group in groups:
            v = group[job["method"]]
            v["diverged"] = v.get("diverged", 0) + int(trial["diverged"])
            if trial["max_m"] is not None:
                v["max_m"] = max(v.get("max_m", 0), trial["max_m"])
    return report


def summarize(root, dest):
    plan = plan_at(root)
    seeds = plan["seeds"]
    levels = list(product(*plan["factors"].values()))
    methods = plan["methods"]
    require(all((dest / f"{s}.json").is_file() for s in seeds), "未收齐全部种子")
    pairs = {}
    series = defaultdict(lambda: defaultdict(list))
    failures = []
    manifests = {}
    resources = []
    for seed in seeds:
        path = dest / f"{seed}.json"
        raw = verify(root, seed, plan)
        require(
            json.dumps(raw, separators=(",", ":"), allow_nan=False)
            == path.read_text(encoding="utf8"),
            "中间结果与原始库复算不一致",
        )
        folder = root / "blocks" / str(seed)
        receipt = load(sorted(folder.glob("try*/receipt.json"))[-1])
        require(
            raw["plan"] == PLAN_HASH
            and raw["source"] == receipt["sha256"]
            and raw["seed"] == seed,
            "复算批次不匹配",
        )
        manifests[seed] = sha(path)
        resources.append({k: raw[k] for k in ["cpu_s", "wall_s", "peak_bytes"]})
        for item in raw["trials"]:
            job = item["job"]
            method = job["method"]
            k = tuple(job[f] for f in plan["factors"])
            key = seed, k, method
            require(
                job["seed"] == seed
                and k in levels
                and method in methods
                and key not in pairs,
                "无效或重复任务",
            )
            pairs[key] = item.get("summary")
            if "failure" in item:
                failures.append(item)
            else:
                for field, values in item["series"].items():
                    series[method][field].extend(values)
    require(len(pairs) == len(seeds) * len(levels) * len(methods), "任务数错")
    overall = {m: aggregate(pairs, m, seeds, levels) for m in methods}
    for m in methods:
        overall[m]["frame_distribution"] = {
            k: distribution(v) for k, v in series[m].items()
        }
    strata = []
    for idx, (name, vals) in enumerate(plan["factors"].items()):
        for val in vals:
            selected = [k for k in levels if k[idx] == val]
            strata.append(
                dict(
                    factor=name,
                    value=val,
                    results={m: aggregate(pairs, m, seeds, selected) for m in methods},
                )
            )
    contrasts = {
        name: compare(pairs, seeds, levels, *name.split("-"), plan)
        for name in ["scaled-ekf", *plan["ablation"]]
    }
    report = dict(
        plan=PLAN_HASH,
        inputs=manifests,
        trials=len(pairs),
        failures=failures,
        overall=overall,
        strata=strata,
        contrasts=contrasts,
        resources=resources,
        cell_order=list(plan["factors"]),
        cells=[
            dict(level=k, methods={m: aggregate(pairs, m, seeds, [k]) for m in methods})
            for k in levels
        ],
    )

    return include_partial_tracks(report, plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(args.root, args.dest)
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    with args.output.open("x", encoding="utf8") as f:
        f.write(encoded)
    print(
        report["trials"],
        len(report["failures"]),
        report["contrasts"]["scaled-ekf"]["inference"],
    )
