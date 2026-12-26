"""Rebuild the paired position comparison independently of the archived test machine."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from math import sqrt, isfinite

from experiments import factorial, study
from .verify import plan_at, require
from .summarize import compare

FIELDS = ["seed", "cell", "input", "ekf_m", "scaled_m"]
ROOT = Path(__file__).resolve().parents[1] / "results" / "planar"


def design():
    plan = plan_at(ROOT)
    require(plan["methods"] == list(study.PLANAR), "方法清单不同")
    require(
        plan["factors"] == {k: list(v) for k, v in factorial.FACTORS.items()},
        "因素清单不同",
    )
    return plan, list(product(*plan["factors"].values()))


def write_rows(stream, plan, levels, seeds):
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for seed in seeds:
        for cell, level in enumerate(levels):
            job = dict(zip(plan["factors"], level), seed=seed)
            row = dict(seed=seed, cell=cell)
            for method in ("ekf", "scaled"):
                trial = factorial.compute(dict(job, method=method), plan["frames"])
                require(
                    row.setdefault("input", trial["source"]) == trial["source"],
                    "跨方法非同源",
                )
                if "failure" in trial:
                    row[method + "_m"] = "failed"
                else:
                    frames = trial["rows"]
                    require(len(frames) == plan["frames"], "轨迹缺帧")
                    row[method + "_m"] = sqrt(
                        sum(r["position"] ** 2 for r in frames) / len(frames)
                    )
            writer.writerow(row)
        stream.flush()


def read_rows(stream, plan, levels):
    reader = csv.DictReader(stream)
    require(reader.fieldnames == FIELDS, "列名错误")
    pairs = {}
    for row in reader:
        seed, idx = int(row["seed"]), int(row["cell"])
        require(
            None not in row and seed in plan["seeds"] and 0 <= idx < len(levels),
            "无效种子或条件",
        )
        fingerprint = row["input"]
        require(
            len(fingerprint) == 64
            and all(c in "0123456789abcdef" for c in fingerprint),
            "输入摘要错误",
        )
        for method in ("ekf", "scaled"):
            key = (seed, levels[idx], method)
            require(key not in pairs, "重复记录")
            x = row[method + "_m"]
            if x == "failed":
                pairs[key] = None
            else:
                v = float(x)
                require(isfinite(v) and v >= 0, "无效误差")
                pairs[key] = {"position": v}
    require(len(pairs) == 2 * len(plan["seeds"]) * len(levels), "记录不全")
    return compare(pairs, plan["seeds"], levels, "scaled", "ekf", plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument(
        "--simulate", action="store_true", help="recompute both methods into a new file"
    )
    args = parser.parse_args()
    plan, levels = design()
    if args.simulate:
        with args.csv.open("x", newline="", encoding="utf8") as f:
            write_rows(f, plan, levels, plan["seeds"])
    with args.csv.open(newline="", encoding="utf8") as f:
        print(json.dumps(read_rows(f, plan, levels), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
