"""按整条轨迹提交。只在同一输入清单、代码和运行环境下续算。"""

import hashlib
import json
import os
import platform
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


def encode(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def identity():
    root = Path(__file__).resolve().parent.parent
    paths = [root / "pyproject.toml"]
    for sub in ["experiments", "robotics_estimation"]:
        paths.extend(sorted((root / sub).glob("*.py")))
    return dict(
        sources={
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
        python=sys.version,
        numpy=np.__version__,
        machine=platform.platform(),
        threads={
            name: os.environ.get(name)
            for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
        },
    )


def utc():
    return datetime.now(timezone.utc).isoformat()


def check(payload, key, checksum):
    if digest(key + "\n" + payload) != checksum:
        raise ValueError("记录摘要不符，请保留该数据库并定位损坏原因")
    return json.loads(payload)


def run(database, config, jobs, compute):
    """compute(job) 返回可序列化字典。模型失败作为结果存档，基础设施异常回滚。"""
    keys = [encode(job) for job in jobs]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("清单为空或含重复任务")
    spec = encode(dict(format=1, config=config, keys=keys, environment=identity()))
    with closing(sqlite3.connect(database, timeout=0, isolation_level=None)) as db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS inputs (id INTEGER PRIMARY KEY CHECK(id=1), spec TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS trials (key TEXT PRIMARY KEY, payload TEXT NOT NULL, checksum TEXT NOT NULL)"
        )
        db.execute("INSERT OR IGNORE INTO inputs VALUES (1,?)", (spec,))
        if db.execute("SELECT spec FROM inputs WHERE id=1").fetchone() != (spec,):
            raise ValueError("输入清单、代码或环境已变化，请用新的运行编号")
        if not {r[0] for r in db.execute("SELECT key FROM trials")}.issubset(keys):
            raise ValueError("意外任务编号")
        db.commit()
        reused = 0
        for key in keys:
            # 计算期间持有单写者事务。进程退出时 SQLite 释放锁并丢弃未提交的整条轨迹。
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT payload,checksum FROM trials WHERE key=?", (key,)
            ).fetchone()
            if row:
                check(row[0], key, row[1])
                reused += 1
            else:
                start = utc()
                result = compute(json.loads(key))
                payload = encode(dict(start=start, end=utc(), result=result))
                db.execute(
                    "INSERT INTO trials VALUES (?,?,?)",
                    (key, payload, digest(key + "\n" + payload)),
                )
            db.commit()
        return dict(
            total=len(keys),
            reused=reused,
            computed=len(keys) - reused,
            manifest=digest(spec),
        )


def read(database, *, complete=True):
    """只读复算。默认拒绝缺项，部分记录仅供故障检查。"""
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        keys = json.loads(
            db.execute("SELECT spec FROM inputs WHERE id=1").fetchone()[0]
        )["keys"]
        saved = {r[0] for r in db.execute("SELECT key FROM trials")}
        if not saved.issubset(keys) or (complete and len(saved) != len(keys)):
            raise ValueError("数据库与任务清单不一致或记录不完整")
        for key in keys:
            if key in saved:
                payload, checksum = db.execute(
                    "SELECT payload,checksum FROM trials WHERE key=?", (key,)
                ).fetchone()
                yield json.loads(key), check(payload, key, checksum)
