"""Compare independent reruns against the scalar and RoboLoc-G audit tables."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import roboloc, study
from .verify import require, load

REFERENCE = (
    Path(__file__).resolve().parents[1] / "results" / "planar" / "secondary.json"
)


def scalar(seeds):
    groups = defaultdict(list)
    for seed in seeds:
        trial = study.scalar(seed)
        by_key = defaultdict(list)
        for record in trial["rows"]:
            require("failure" not in record, f"标量更新失败 {seed} {record}")
            k = record["method"] + "@" + str(record["weight"])
            by_key[k].append(record["estimate"] - record["truth"])
        require(len(by_key) == 30, "方法或权重缺失")
        for key, errors in by_key.items():
            require(len(errors) == 64, "标量任务缺失")
            groups[key].append(errors)
    result = {}
    for key, values in groups.items():
        a = np.asarray(values)
        result[key] = dict(
            failures=0,
            rmse=float(np.sqrt((a * a).mean(axis=1)).mean()),
            maxabs=float(abs(a).max()),
            bias=float(a.mean()),
        )
    return result


def supported(times, xyz, at, original):
    require(
        len(times) == 1198
        and np.flatnonzero(np.diff(times) <= 0).tolist() == [1]
        and times[1] == times[2],
        "时间异常与 E01 不匹配",
    )
    return original(times[3:], xyz[3:], at)


def ranging(folder, take):
    require(take in study.HELD, "未知留出")
    dataset = roboloc.Dataset(folder)
    try:
        inputs = dataset._read(take)
    except ValueError as exc:
        if take != "zigzag3" or "参考时间严格递增" not in str(exc):
            raise
        original = roboloc.interpolate
        with patch.object(
            roboloc, "interpolate", lambda t, x, a: supported(t, x, a, original)
        ):
            inputs = dataset._read(take)
    else:
        require(take != "zigzag3", "未复现登记的时间冲突")
    obs, (valid, _), _ = inputs
    out = {}
    for method in study.COMMON:
        trial = study.range_trial(method, inputs)
        require("failure" not in trial, f"{take} {method} 运行失败")
        require(len(trial["rows"]) == len(obs[0]), "测距记录缺失")
        out[method] = dict(
            n=int(valid.sum()), **{k: trial["summary"][k] for k in ("rmse", "xy", "z")}
        )
    return dict(n=len(obs[0]), methods=out)


def compare(actual, expected, path=""):
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f"字段不一致 {path}")
        for k, v in expected.items():
            compare(actual[k], v, path + "/" + k)
    elif type(expected) is int:
        require(actual == expected, f"计数不一致 {path}")
    else:
        require(
            np.isclose(actual, expected, rtol=0, atol=1e-6),
            f"超差 {path} {actual} vs {expected}",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["scalar", "all-uwb", *study.HELD])
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    reference = load(REFERENCE)
    if args.task == "scalar":
        result = scalar(range(7201, 7233))
        compare(result, reference["scalar"])
        print(json.dumps(result, indent=2))
    else:
        if not args.data:
            parser.error("需要 --data 指向原始压缩包所在目录")
        for take in study.HELD if args.task == "all-uwb" else [args.task]:
            result = ranging(args.data, take)
            compare(result, reference["uwb"][take])
            print(
                take,
                "E01 supplementary" if take == "zigzag3" else "held out",
                json.dumps(result),
                flush=True,
            )
    print("audit comparison passed")
