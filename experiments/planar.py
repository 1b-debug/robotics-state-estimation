"""平面定位实验。模型输入与评价真值分开，所有方法重用同一观测序列。"""

from dataclasses import dataclass
from .recalibration import correct as recalibrate
from time import perf_counter_ns
import numpy as np
from robotics_estimation import (
    cubature,
    descent,
    iterated,
    planar as p,
    ekf_predict,
    ekf_update,
    ukf_predict,
    ukf_update,
    particle_update,
    update as linear_update,
)

METHODS = ("ekf", "fixed4", "search", "scaled", "ukf", "ckf", "sqrt", "pf")
Q = np.diag([0.012, 0.012, 0.006]) ** 2
R = np.diag([0.12, 0.045]) ** 2
DT = 0.1


@dataclass(frozen=True)
class Frame:
    v: float
    w: float
    landmark: np.ndarray
    z: np.ndarray | None
    noise_scale: float = 1.0


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def scenario(seed, platform, hard, n=80, *, repeated=None, turn=1.0, noise_scale=1.0):
    if repeated is None:
        repeated = hard
    if not np.isfinite(noise_scale) or noise_scale <= 0 or not np.isfinite(turn):
        raise ValueError("噪声标度或转弯输入无效")
    if platform not in ("diff", "car"):
        raise ValueError("未知运动模型")
    rng = np.random.default_rng(seed)
    start = np.array([0.0, 0.0, 2.91])
    P = np.diag([0.7, 0.7, 0.4] if hard else [0.12, 0.12, 0.08]) ** 2
    state = start + np.sqrt(np.diag(P)) * rng.normal(size=3)
    state[2] = wrap(state[2])
    frames, truth = [], []
    for t in range(n):
        if platform == "diff":
            d = 0.16 * np.cos(t / 16) * turn
            v, w = p.differential(0.55 - d, 0.55 + d, 0.46)
        else:
            v, w = p.bicycle(1.75, 0.52 * np.cos(t / 16) * turn, 2.25)
        state = p.propagate(state, v, w, DT) + rng.normal(size=3) * np.sqrt(np.diag(Q))
        state[2] = wrap(state[2])
        landmark = (
            np.array([-0.6, 0.3])
            if repeated and t % 8
            else np.array([[-3.0, 0.5], [0.5, 3.0], [-8.0, -2.0]])[t % 3]
        )
        z = (
            p.observe(state, landmark)
            + rng.normal(size=2) * np.sqrt(np.diag(R)) * noise_scale
        )
        z[1] = wrap(z[1])
        frames.append(Frame(v, w, landmark, None if 31 <= t < 37 else z, noise_scale))
        truth.append(state.copy())
    return start, P, frames, np.array(truth)


class Particles:
    """对粒子做向量化恒曲率传播。重采样后的均值与协方差使用环形航向。"""

    def __init__(self, x, P, seed, n=1024):
        self.rng = np.random.default_rng([seed, 901])
        self.points = self.rng.multivariate_normal(x, P, n)
        self.weights = np.full(n, 1 / n)

    def step(self, f):
        a = self.points
        half = f.w * DT / 2
        distance = f.v * DT * np.sinc(half / np.pi)
        a[:, 0] += distance * np.cos(a[:, 2] + half)
        a[:, 1] += distance * np.sin(a[:, 2] + half)
        a[:, 2] += 2 * half
        a += self.rng.normal(size=a.shape) * np.sqrt(np.diag(Q))
        a[:, 2] = wrap(a[:, 2])
        ess = None
        if f.z is not None:
            dx, dy = (f.landmark - a[:, :2]).T
            dr = f.z[0] - np.hypot(dx, dy)
            db = wrap(f.z[1] - np.arctan2(dy, dx) + a[:, 2])
            ll = -0.5 * (dr**2 / R[0, 0] + db**2 / R[1, 1]) / f.noise_scale**2
            self.points, self.weights, ess = particle_update(
                a, self.weights, ll, self.rng
            )
        a = self.points
        x = self.weights @ a
        x[2] = np.arctan2(
            self.weights @ np.sin(a[:, 2]), self.weights @ np.cos(a[:, 2])
        )
        d = a - x
        d[:, 2] = wrap(d[:, 2])
        return x, (d.T * self.weights) @ d, ess


class Tracker:
    def __init__(self, method, x, P, seed):
        if method not in (
            *METHODS,
            "fixed2",
            "fixed3",
            "endpoint1",
            "endpoint3",
            "recal",
            "retain",
        ):
            raise ValueError(method)
        self.method = method
        self.x = x.copy()
        self.P = np.linalg.cholesky(P) if method == "sqrt" else P.copy()
        self.pf = Particles(x, P, seed) if method == "pf" else None

    def step(self, f):
        m = self.method
        noise = R * f.noise_scale**2
        x, P = self.x, self.P

        def motion(a):
            return p.propagate(a, f.v, f.w, DT)

        def transition(a):
            return p.transition_jacobian(a, f.v, f.w, DT)

        def h(a):
            return p.observe(a, f.landmark)

        def dh(a):
            return p.observation_jacobian(a, f.landmark)

        z = f.z
        status = "missing" if z is None else "updated"
        cost = derivatives = 0
        nis = ess = None
        if m == "pf":
            x, P, ess = self.pf.step(f)
            cost = len(self.pf.points)
        elif m in ("sqrt", "ckf"):
            pred, correct = (
                (cubature.sr_predict, cubature.sr_update)
                if m == "sqrt"
                else (cubature.predict, cubature.update)
            )
            x, P = pred(
                x, P, motion, np.sqrt(Q) if m == "sqrt" else Q, state_angles=(2,)
            )
            x, P, nis, _ = correct(
                x,
                P,
                z,
                h,
                np.sqrt(noise) if m == "sqrt" else noise,
                angles=(1,),
                state_angles=(2,),
            )
            cost = 6
        elif m == "ukf":
            x, P = ukf_predict(x, P, motion, Q, state_angles=(2,))
            x, P, nis, _ = ukf_update(x, P, z, h, noise, angles=(1,))
            cost = 7
        else:
            x, P = ekf_predict(x, P, motion, Q, transition)
            args = x, P, z, h, noise, dh
            if m in ("recal", "retain"):
                x, P, nis, status = recalibrate(
                    *args, angles=(1,), state_angles=(2,), withdraw=m == "recal"
                )
                cost, derivatives = 1, 2
            elif m == "ekf":
                x, P, nis, _ = ekf_update(*args, angles=(1,))
                cost = derivatives = 1
            else:
                if m in ("fixed2", "fixed3", "fixed4", "endpoint1", "endpoint3"):
                    r = iterated.update(
                        *args,
                        angles=(1,),
                        state_angles=(2,),
                        max_iter=int(m[-1]),
                        atol=None,
                    )
                    cost = derivatives = r.iterations
                else:
                    r = descent.update(
                        *args,
                        angles=(1,),
                        state_angles=(2,),
                        max_calls=4,
                        scaled_tol=0.05 if m == "scaled" else None,
                    )
                    cost, derivatives = r.model_calls, r.jacobian_calls
                x, P, nis, status = r.mean, r.covariance, r.prior_nis, r.reason
                if m.startswith("endpoint") and z is not None:
                    # 原预测协方差只修正一次。零残差占位不会影响 Joseph 协方差。
                    H = dh(x)
                    P = linear_update(args[0], args[1], H @ args[0], H, noise)[1]
                    derivatives += 1
        x = x.copy()
        x[2] = wrap(x[2])
        self.x, self.P = x, P
        return (
            x,
            P @ P.T if m == "sqrt" else P,
            dict(
                status=status,
                nis=nis,
                ess=ess,
                calls=cost if z is not None else 0,
                jacobians=derivatives if z is not None else 0,
            ),
        )


def replay(method, seed, inputs):
    x, P, frames, truth = inputs
    tracker = Tracker(method, x, P, seed)
    for t, f in enumerate(frames):
        begin = perf_counter_ns()
        x, P, stats = tracker.step(f)
        us = (perf_counter_ns() - begin) * 0.001
        error = x - truth[t]
        error[2] = wrap(error[2])
        nees = None
        try:
            white = np.linalg.solve(np.linalg.cholesky(P), error)
            nees = float(white @ white)
        except np.linalg.LinAlgError:
            pass
        yield dict(
            t=t,
            estimate=x.tolist(),
            truth=truth[t].tolist(),
            cov=P.tolist(),
            position=float(np.linalg.norm(error[:2])),
            heading=float(error[2]),
            nees=nees,
            us=us,
            **stats,
        )
