"""复算 Raitoharju 等 (2018), arXiv:1704.01113v2 表 I、II 部分单元格。"""

import json
import numpy as np
from robotics_estimation import cubature, ekf_update, iterated

X = np.array([2.75])
P = np.eye(1)
Z = np.zeros(1)
R = np.array([[1e-4]])
TARGET = np.array([-7.64, 58.28, -1.77, 2.60, -6.66, 48.47])


def derivative(x):
    return np.diag(1 / (1 + x**2))


def integrate(radius, size, mean, variance):
    """以中点积分计算 KL(真实后验 || 估计高斯)，避免概率为零时取对数。"""
    step = 2 * radius / size
    x = (np.arange(size) + 0.5) * step - radius
    logp = -0.5 * ((x - X[0]) ** 2 + np.arctan(x) ** 2 / R[0, 0])
    base = logp.max()
    mass = np.exp(logp - base)
    logp -= base + np.log(step * mass.sum())
    mass /= mass.sum()
    logq = -0.5 * (np.log(2 * np.pi * variance) + (x - mean) ** 2 / variance)
    return float(mass @ (logp - logq))


def reproduce():
    args = X, P, Z, np.arctan, R

    def sequence(dh):
        return np.array(
            [
                iterated.update(*args, dh=dh, max_iter=k, atol=None).mean[0]
                for k in range(1, 7)
            ]
        )

    analytic = sequence(derivative)
    numeric = sequence(None)
    errors = np.abs(analytic - TARGET)
    data = dict(
        iekf=analytic.tolist(),
        max_abs_error=float(errors.max()),
        table_I=bool(np.all(errors <= 0.0050001)),
        numeric=numeric.tolist(),
    )
    ck = cubature.update(*args)
    sr = cubature.sr_update(X, P, Z, np.arctan, np.sqrt(R))
    data["factor_match"] = bool(
        np.max(np.abs(ck[0] - sr[0])) <= 1e-12
        and np.max(np.abs(ck[1] - sr[1] @ sr[1].T)) <= 1e-12
    )
    for method, estimate, reference in [
        ("EKF", ekf_update(*args, dh=derivative), 4009.10),
        ("CKF", ck, 3370.78),
    ]:
        m, v = float(estimate[0][0]), float(estimate[1][0, 0])
        coarse, fine = [integrate(r, n, m, v) for r, n in [(1, 20000), (2, 80000)]]
        data[method] = dict(
            mean=m,
            variance=v,
            coarse=coarse,
            fine=fine,
            difference=fine - reference,
            table_II=abs(coarse - fine) < 1e-5
            and max(abs(coarse - reference), abs(fine - reference)) <= 0.01,
        )
    return data


if __name__ == "__main__":
    print(json.dumps(reproduce(), indent=2, allow_nan=False))
