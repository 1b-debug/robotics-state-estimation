"""Deterministic display export for one preselected complete block (no raw video)."""

import json
import sqlite3
import argparse
from pathlib import Path
from contextlib import closing

from .verify import verify, require, plan_at, PLAN_HASH

METHODS = ("ekf", "scaled", "fixed2", "fixed4", "search", "ckf", "sqrt", "ukf", "pf")


def export(root):
    plan = plan_at(root)
    seed = plan["seeds"][0]
    batch = verify(root, seed, plan)
    db = root / "blocks" / str(seed) / "data.sqlite"
    cells = {}
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        for key, payload in con.execute("select key,payload from trials order by key"):
            job = json.loads(key)
            m = job["method"]
            if m not in METHODS:
                continue
            k = "-".join(
                [
                    job["platform"],
                    str(int(job["hard"])),
                    str(int(job["repeated"])),
                    str(int(job["turn"] == 1)),
                    str(int(job["noise_scale"])),
                ]
            )
            trial = json.loads(payload)["result"]
            require("failure" not in trial, "演示必须标明失败，停止导出")
            rows = trial["rows"]
            truth = [[round(x, 6) for x in r["truth"][:2]] for r in rows]
            cell = cells.setdefault(
                k, dict(truth=truth, source=trial["source"], tracks={})
            )
            require(
                cell["truth"] == truth and cell["source"] == trial["source"],
                "输入不匹配",
            )
            track = []
            for r in rows:
                cov = r["cov"]
                track.append(
                    [round(x, 6) for x in r["estimate"][:2]]
                    + [
                        float(format(v, ".8g"))
                        for v in (cov[0][0], cov[0][1], cov[1][1])
                    ]
                )
            cell["tracks"][m] = track
    require(
        len(cells) == 32
        and all(set(c["tracks"]) == set(METHODS) for c in cells.values()),
        "覆盖不足",
    )
    return dict(
        plan=PLAN_HASH,
        seed=seed,
        sha=batch["source"],
        missing=plan["params"]["missing_frames"],
        dt=plan["params"]["dt_s"],
        cells=cells,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = export(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
    print(data["seed"], len(data["cells"]), len(METHODS), args.output.stat().st_size)
