"""在子进程中模拟非正常退出，验证恢复不重复和校验失败行为。"""

from contextlib import closing
import sqlite3
import subprocess
import sys
from pathlib import Path
import pytest
from experiments import checkpoint as cp
from experiments.resume_demo import JOBS, CONFIG, numerical, compute


def test_process_exit(tmp_path):
    interrupted = tmp_path / "interrupted.sqlite"
    control = tmp_path / "clean.sqlite"
    source = """
import os,sys
from experiments import checkpoint
from experiments.resume_demo import JOBS,CONFIG,compute
def crash(job):
    value=compute(job)
    if job==JOBS[3]:
        os._exit(73)
    return value
checkpoint.run(sys.argv[1],CONFIG,JOBS,crash)
"""
    result = subprocess.run(
        [sys.executable, "-c", source, str(interrupted)],
        cwd=Path(__file__).resolve().parents[1],
        timeout=45,
    )
    assert result.returncode == 73
    partial = list(cp.read(interrupted, complete=False))
    assert [j for j, _ in partial] == JOBS[:3]
    with pytest.raises(ValueError):
        list(cp.read(interrupted))
    executed = []

    def record(job):
        executed.append(job)
        return compute(job)

    receipt = cp.run(interrupted, CONFIG, JOBS, record)
    assert receipt["reused"] == 3 and executed == JOBS[3:]
    assert list(cp.read(interrupted))[:3] == partial
    assert cp.run(interrupted, CONFIG, JOBS, record)["computed"] == 0
    assert executed == JOBS[3:]
    cp.run(control, CONFIG, JOBS, compute)
    assert list(numerical(interrupted)) == list(numerical(control))


def test_reject_changed_manifest_duplicate_or_corrupt(tmp_path):
    path = tmp_path / "changes.sqlite"
    jobs = [dict(seed=5)]
    with pytest.raises(ValueError):
        cp.run(path, {}, jobs * 2, dict)
    cp.run(path, {}, jobs, dict)
    with pytest.raises(ValueError):
        cp.run(path, {"new": 1}, jobs, dict)
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE trials SET payload='{}'")
        db.commit()
    with pytest.raises(ValueError, match="摘要"):
        cp.run(path, {}, jobs, dict)
    with pytest.raises(ValueError, match="摘要"):
        list(cp.read(path))


def test_lock_and_failure_denominator(tmp_path):
    path = tmp_path / "lock.sqlite"

    def error(job):
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            cp.run(path, {}, [job], dict)
        return dict(status="failed", reason="singular")

    cp.run(path, {}, [{"seed": 1}], error)
    assert cp.run(path, {}, [{"seed": 1}], dict)["computed"] == 0
    assert list(cp.read(path))[0][1]["result"]["status"] == "failed"
