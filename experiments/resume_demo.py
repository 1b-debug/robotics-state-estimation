"""在新数据库上演示断点恢复。示例只用开发序列。"""

import argparse
import json
from . import checkpoint
from .planar import replay, scenario
from .pilot import summarize

JOBS = [
    dict(platform=p, seed=51, method=m)
    for p in ["diff", "car"]
    for m in ["ekf", "scaled", "sqrt", "pf"]
]
CONFIG = {"purpose": "resume-demo", "hard": True, "steps": 40}


def compute(job):
    inputs = scenario(job["seed"], job["platform"], CONFIG["hard"], CONFIG["steps"])
    rows = list(replay(job["method"], job["seed"], inputs))
    return dict(summary=summarize(rows), rows=rows)


def numerical(database):
    for job, record in checkpoint.read(database):
        rows = record["result"]["rows"]
        for row in rows:
            row.pop("us")
        yield job, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("database")
    args = parser.parse_args()
    print(json.dumps(checkpoint.run(args.database, CONFIG, JOBS, compute)))
    print(checkpoint.digest(checkpoint.encode(list(numerical(args.database)))))
