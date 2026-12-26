"""单独控制迭代步数、协方差线性化位置和回溯。"""

from pathlib import Path
import sys
import json
from . import checkpoint as cp
from .factorial import jobs, compute

METHODS = ("ekf", "endpoint1", "fixed3", "endpoint3", "search")


def run(seed, path):
    if seed not in (61, 62, 63):
        raise ValueError("开发种子范围错误")
    return cp.run(
        path,
        dict(purpose="endpoint-dev01", steps=50),
        jobs(seed, METHODS),
        lambda j: compute(j, 50),
    )


if __name__ == "__main__":
    print(json.dumps(run(int(sys.argv[1]), Path(sys.argv[2]))))
