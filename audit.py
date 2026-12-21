"""只读复核已发布的轨迹、每维 NEES 和线性滤波后端。"""

import gzip
import json
from pathlib import Path
import numpy as np
from robotics_estimation import predict, update, AdaptiveNoise


def audit():
    rows = json.loads(gzip.decompress(Path("results/rows.json.gz").read_bytes()))
    maximum = np.zeros(2)
    count = 0
    for case, runs in rows.items():
        for seed, run in runs.items():
            frames = run["frames"]
            truth = np.array([f[3] for f in frames])
            for method, data in run["methods"].items():
                states = np.array(data["states"])
                cov = np.array(data["covariances"])
                error = states - truth
                valid = np.linalg.eigvalsh(cov)[:, 0] > 1e-12
                assert (~valid).sum() == data["invalid_nees"]
                a, b, c = cov[valid, 0, 0], cov[valid, 0, 1], cov[valid, 1, 1]
                u, v = error[valid].T
                # 二阶逆矩阵的显式二次型，独立于评分函数。
                nees = (
                    (c * u * u - 2 * b * u * v + a * v * v) / (2 * (a * c - b * b))
                ).mean()
                np.testing.assert_allclose(nees, data["nees"], atol=1e-10, rtol=1e-10)
                if case == "nonlinear" or method not in ("F", "Q", "I", "QI"):
                    continue
                x, p = np.array([4.0, 0.0]), np.eye(2)
                model = AdaptiveNoise(method)
                rejected = 0
                for i, (dt, q, z, _) in enumerate(frames):
                    g = np.array([dt**2 / 2, dt]) * 0.6
                    x, p = predict(
                        x, p, [[1, dt], [0, 1]], np.outer(g, g), backend="cpp"
                    )
                    x, p, nis, ok = update(
                        x,
                        p,
                        None if z is None else [z],
                        [[1, 0]],
                        [[0.16 * model.scale(q)]],
                        gate=9,
                        backend="cpp",
                    )
                    model.observe(nis, 1)
                    rejected += int(z is not None and not ok)
                    for j, (value, ref) in enumerate(((x, states[i]), (p, cov[i]))):
                        np.testing.assert_allclose(
                            value,
                            ref,
                            atol=1e-10,
                            rtol=1e-10,
                            err_msg=f"{case}/{seed}/{method}/{i}",
                        )
                        maximum[j] = max(maximum[j], np.max(np.abs(value - ref)))
                    count += 1
                assert rejected == data["rejected"]
    print(
        f"{count} 步，状态和协方差最大绝对差分别为 {maximum[0]:.6g} 和 {maximum[1]:.6g}"
    )


if __name__ == "__main__":
    audit()
