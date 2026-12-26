"""Export the public main comparison without disclosing machine-specific run receipts."""

import argparse
import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .reproduce import design, FIELDS, read_rows
from .verify import verify, require, plan_at, load


def extract(root, plan, levels, seed):
    verified = verify(root, seed, plan)
    db = root / "blocks" / str(seed) / "data.sqlite"
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        sources = {
            key: json.loads(payload)["result"]["source"]
            for key, payload in conn.execute("select key,payload from trials")
        }
    cells = {}
    for item in verified["trials"]:
        job = item["job"]
        method = job["method"]
        if method not in {"scaled", "ekf"}:
            continue
        index = levels.index(tuple(job[f] for f in plan["factors"]))
        key = json.dumps(job, sort_keys=True, separators=(",", ":"))
        row = cells.setdefault(index, dict(seed=seed, cell=index, input=sources[key]))
        require(row["input"] == sources[key], "输入不一致")
        row[method + "_m"] = (
            "failed" if "failure" in item else item["summary"]["position"]
        )
    return [cells[i] for i in range(len(levels))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    plan, levels = design()
    require(plan == plan_at(args.root), "方案不一致")
    reference = load(args.root / "report.json")["contrasts"]["scaled-ekf"]
    rows = [
        row for seed in plan["seeds"] for row in extract(args.root, plan, levels, seed)
    ]
    from io import StringIO

    stream = StringIO()
    w = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    stream.seek(0)
    result = read_rows(stream, plan, levels)
    require(json.loads(json.dumps(result)) == reference, "主对照复算不一致")
    with args.target.open("x", encoding="utf8", newline="") as f:
        f.write(stream.getvalue())
    print(len(rows), result["inference"])


if __name__ == "__main__":
    main()
