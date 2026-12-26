"""在独立目录复跑平面试验，保存当地环境，不生成原始签收记录。"""

import argparse
from pathlib import Path
import json
from experiments import checkpoint as cp, factorial
from .reproduce import design
from .verify import require, stats, PLAN_HASH, sha, failed_trial
from .summarize import aggregate, compare, include_partial_tracks


def block(folder, seed, plan):
    path = folder / f"seed-{seed}.sqlite"
    config = {"purpose": "independent-replay", "seed": seed, "plan": PLAN_HASH}
    result = cp.run(
        path,
        config,
        factorial.jobs(seed, plan["methods"]),
        lambda job: factorial.compute(job, plan["frames"]),
    )
    print(seed, result, flush=True)
    return path


def collect(path, seed, plan, levels):
    pairs = {}
    sources = {}
    failed = []
    for job, record in cp.read(path):
        require(job["seed"] == seed, "种子不一致")
        level = tuple(job[k] for k in plan["factors"])
        method = job["method"]
        key = seed, level, method
        require(
            level in levels and method in plan["methods"] and key not in pairs,
            "任务不一致",
        )
        trial = record["result"]
        require(
            sources.setdefault(level, trial["source"]) == trial["source"], "输入不一致"
        )
        if "failure" in trial:
            failed.append(failed_trial(job, trial))
            pairs[key] = None
        else:
            pairs[key] = stats(trial["rows"], trial["summary"], plan, method)[0]
    require(len(pairs) == len(levels) * len(plan["methods"]), "任务不全")
    return pairs, failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, help="只核查指定种子，不生成全样本结论")
    args = parser.parse_args()
    plan, levels = design()
    seeds = plan["seeds"] if args.seed is None else [args.seed]
    require(all(s in plan["seeds"] for s in seeds), "种子不在登记范围")
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / (
        "replay.json" if args.seed is None else f"check-{args.seed}.json"
    )
    require(not dest.exists(), "已存在结果，禁止覆盖")
    pairs = {}
    failures = []
    sources = {}
    for seed in seeds:
        path = block(args.output, seed, plan)
        group, failed = collect(path, seed, plan, levels)
        pairs.update(group)
        failures.extend(failed)
        sources[seed] = sha(path)
    contrasts = {}
    if args.seed is None:
        for label in ["scaled-ekf", *plan["ablation"]]:
            contrasts[label] = compare(pairs, seeds, levels, *label.split("-"), plan)
    result = dict(
        purpose="independent-replay",
        design=PLAN_HASH,
        environment=cp.identity(),
        inputs=sources,
        failures=failures,
        trials=len(pairs),
        contrasts=contrasts,
        overall={m: aggregate(pairs, m, seeds, levels) for m in plan["methods"]},
        cells=[
            dict(
                level=k,
                methods={m: aggregate(pairs, m, seeds, [k]) for m in plan["methods"]},
            )
            for k in levels
        ],
    )
    include_partial_tracks(result, plan)
    with dest.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, ensure_ascii=False, indent=2)
    print(len(pairs), len(failures), contrasts.get("scaled-ekf", {}).get("inference"))


if __name__ == "__main__":
    main()
