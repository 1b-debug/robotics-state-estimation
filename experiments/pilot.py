"""开发专用。按轨迹保留原始记录和失败分母。"""

import json
import os
from pathlib import Path
from collections import Counter
import numpy as np
from .planar import METHODS, replay, scenario


def summarize(rows):
    def data(k):
        return [r[k] for r in rows if r[k] is not None]

    def rms(k):
        return float(np.sqrt(np.mean(np.square(data(k)))))

    return dict(
        position=rms("position"),
        heading=rms("heading"),
        max_m=max(data("position")),
        p95_m=float(np.quantile(data("position"), 0.95)),
        us_median=float(np.median(data("us"))),
        us95=float(np.quantile(data("us"), 0.95)),
        nees=float(np.mean(data("nees"))) if data("nees") else None,
        invalid_nees=len(rows) - len(data("nees")),
        nis=float(np.mean(data("nis"))) if data("nis") else None,
        calls=sum(data("calls")),
        jacobians=sum(data("jacobians")),
        status=dict(Counter(data("status"))),
    )


def main(out):
    summaries = []
    with (out / "frames.jsonl").open("x", encoding="utf8") as f:
        for platform in ["diff", "car"]:
            for hard in [False, True]:
                for seed in range(51, 54):
                    inputs = scenario(seed, platform, hard)
                    for method in METHODS:
                        key = dict(
                            platform=platform, hard=hard, seed=seed, method=method
                        )
                        rows = []
                        try:
                            for row in replay(method, seed, inputs):
                                print(
                                    json.dumps({**key, **row}, allow_nan=False), file=f
                                )
                                rows.append(row)
                            summaries.append(dict(**key, **summarize(rows)))
                        except (
                            ValueError,
                            FloatingPointError,
                            np.linalg.LinAlgError,
                        ) as e:
                            summaries.append(
                                dict(**key, failure=str(e), steps=len(rows))
                            )
    (out / "summary.json").write_text(
        json.dumps(summaries, allow_nan=False, indent=2), encoding="utf8"
    )
    for m in METHODS:
        group = [r for r in summaries if r["method"] == m and "failure" not in r]
        print(
            m,
            len(group),
            [
                round(float(np.mean([r[k] for r in group])), 5)
                for k in ["position", "heading", "us_median", "calls", "invalid_nees"]
            ]
            if group
            else [],
        )
    print("failures", sum("failure" in r for r in summaries))


if __name__ == "__main__":
    main(Path(os.environ["RUN_FOLDER"]))
