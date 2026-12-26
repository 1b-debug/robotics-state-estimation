"""Double-precision Gaussian and particle filters."""

from collections import deque
from collections.abc import Callable
import numpy as np
from numpy import ndarray
from .native import native

__version__ = "0.2.0"


def _array(a: object, shape: tuple | None = None) -> ndarray:
    a = np.asarray(a, dtype=np.float64, order="C")
    if not a.size or not np.isfinite(a).all() or (shape and a.shape != shape):
        raise ValueError(f"需要形状为 {shape} 的有限非空数组，收到 {a.shape}")
    return a


def _cov(p: ndarray, n: int) -> ndarray:
    p = _array(p, (n, n))
    if (
        not np.allclose(p, p.T, atol=1e-12, rtol=1e-10)
        or np.linalg.eigvalsh(p)[0] < -1e-12
    ):
        raise ValueError("协方差必须对称半正定")
    return (p + p.T) / 2


def _state(x: ndarray, p: ndarray) -> tuple:
    x = _array(x)
    if x.ndim != 1:
        raise ValueError("状态必须为向量")
    return x, _cov(p, len(x))


def _gate(gate: float) -> None:
    if not gate >= 0:
        raise ValueError("门限不能为负")


def predict(
    x: ndarray, P: ndarray, F: ndarray, Q: ndarray, backend: str = "numpy"
) -> tuple:
    x, P = _state(x, P)
    F, Q = _array(F, P.shape), _cov(Q, len(x))
    if backend == "cpp":
        return native(x, P, F, Q)[:2]
    if backend != "numpy":
        raise ValueError("未知后端")
    return _state(F @ x, F @ P @ F.T + Q)


def update(
    x: ndarray,
    P: ndarray,
    z: ndarray | None,
    H: ndarray,
    R: ndarray,
    gate: float = float("inf"),
    backend: str = "numpy",
) -> tuple:
    x, P = _state(x, P)
    _gate(gate)
    if z is None:
        return x, P, None, False
    z = _array(z)
    if z.ndim != 1:
        raise ValueError("观测必须为向量")
    H, R = _array(H, (len(z), len(x))), _cov(R, len(z))
    if backend == "cpp":
        return native(x, P, z, H, R, gate=gate)
    if backend != "numpy":
        raise ValueError("未知后端")
    residual = z - H @ x
    cross = P @ H.T
    S = H @ cross + R
    np.linalg.cholesky(S)
    nis = float(residual @ np.linalg.solve(S, residual))
    if not np.isfinite(nis):
        raise ValueError("NIS 不是有限值")
    if nis > gate:
        return x, P, nis, False
    gain = np.linalg.solve(S, cross.T).T
    A = np.eye(len(x)) - gain @ H
    return (*_state(x + gain @ residual, A @ P @ A.T + gain @ R @ gain.T), nis, True)


def jacobian(f: Callable, x: ndarray, step: float = 1e-5) -> ndarray:
    return np.column_stack(
        [(f(x + d) - f(x - d)) / (2 * step) for d in np.eye(len(x)) * step]
    )


def _wrap(delta: ndarray, angles: tuple) -> ndarray:
    delta = delta.copy()
    for i in angles:
        delta[..., i] = (delta[..., i] + np.pi) % (2 * np.pi) - np.pi
    return delta


def ekf_predict(
    x: ndarray, P: ndarray, f: Callable, Q: ndarray, df: Callable | None = None
) -> tuple:
    x, P = _state(x, P)
    F = jacobian(f, x) if df is None else df(x)
    return _state(f(x), predict(x, P, F, Q)[1])


def ekf_update(
    x: ndarray,
    P: ndarray,
    z: ndarray | None,
    h: Callable,
    R: ndarray,
    dh: Callable | None = None,
    angles: tuple = (),
    gate: float = np.inf,
) -> tuple:
    x, P = _state(x, P)
    _gate(gate)
    if z is None:
        return x, P, None, False
    y = h(x)
    H = jacobian(lambda a: _wrap(h(a) - y, angles), x) if dh is None else dh(x)
    return update(x, P, _wrap(_array(z, y.shape) - y, angles) + H @ x, H, R, gate)


def _transform(
    x: ndarray, P: ndarray, f: Callable, noise: ndarray, angles: tuple = ()
) -> tuple:
    # Positive symmetric weights with lambda=1. Regenerate after process noise.
    x, P = _state(x, P)
    n = len(x)
    values, basis = np.linalg.eigh(P)
    offsets = (basis * np.sqrt((n + 1) * np.maximum(values, 0))).T
    points = np.vstack((x, x + offsets, x - offsets))
    w = np.full(2 * n + 1, 0.5 / (n + 1))
    w[0] *= 2
    mapped = _array([f(point) for point in points])
    if mapped.ndim != 2:
        raise ValueError("变换必须返回一维向量")
    mean = w @ mapped
    for i in angles:
        s, c = w @ np.sin(mapped[:, i]), w @ np.cos(mapped[:, i])
        if np.hypot(s, c) < 1e-12:
            raise ValueError("圆均值未定义")
        mean[i] = np.arctan2(s, c)
    diff = _wrap(mapped - mean, angles)
    return (
        mean,
        (diff.T * w) @ diff + _cov(noise, len(mean)),
        ((points - x).T * w) @ diff,
    )


def ukf_predict(
    x: ndarray, P: ndarray, f: Callable, Q: ndarray, *, state_angles: tuple = ()
) -> tuple:
    mean, covariance, _ = _transform(x, P, f, Q, state_angles)
    if mean.shape != np.shape(x):
        raise ValueError("运动模型不能改变状态维度")
    return _state(mean, covariance)


def ukf_update(
    x: ndarray,
    P: ndarray,
    z: ndarray | None,
    h: Callable,
    R: ndarray,
    angles: tuple = (),
    gate: float = np.inf,
) -> tuple:
    x, P = _state(x, P)
    _gate(gate)
    if z is None:
        return x, P, None, False
    mean, S, cross = _transform(x, P, h, R, angles)
    d = _wrap(_array(z, mean.shape) - mean, angles)
    np.linalg.cholesky(S)
    nis = float(d @ np.linalg.solve(S, d))
    if not np.isfinite(nis):
        raise ValueError("NIS 不是有限值")
    if nis > gate:
        return x, P, nis, False
    K = np.linalg.solve(S, cross.T).T
    return (*_state(x + K @ d, P - K @ S @ K.T), nis, True)


def particle_update(
    points: ndarray,
    weights: ndarray,
    log_likelihood: ndarray,
    rng: np.random.Generator,
    threshold: float = 0.5,
) -> tuple:
    points = _array(points)
    n = len(points)
    weights = _array(weights, (n,))
    if (
        points.ndim != 2
        or min(weights) < 0
        or not np.any(weights > 0)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("粒子云或阈值无效")
    with np.errstate(divide="ignore"):
        logw = np.log(weights) + _array(log_likelihood, (n,))
    w = np.exp(logw - logw.max())
    w /= w.sum()
    ess = 1 / (w @ w)
    if ess < n * threshold:
        cdf = w.cumsum()
        cdf[-1] = 1
        idx = np.searchsorted(cdf, (rng.random() + np.arange(n)) / n, side="right")
        return points[idx], np.full(n, 1 / n), ess
    return points, w, ess


def smooth(
    states: ndarray, covs: ndarray, transitions: ndarray, process: ndarray
) -> tuple:
    """Offline RTS. Index k in transitions/process maps k to k+1."""
    states, covs = _array(states).copy(), _array(covs).copy()
    if not len(states) == len(covs) == len(transitions) + 1 == len(process) + 1:
        raise ValueError("需要 T 个状态及 T-1 个转移矩阵和过程协方差")
    _state(states[-1], covs[-1])
    for k in reversed(range(len(states) - 1)):
        prior, V = predict(states[k], covs[k], transitions[k], process[k])
        J = np.linalg.solve(V, transitions[k] @ covs[k]).T
        states[k], covs[k] = _state(
            states[k] + J @ (states[k + 1] - prior),
            covs[k] + J @ (covs[k + 1] - V) @ J.T,
        )
    return states, covs


class AdaptiveNoise:
    """One instance per track and sensor. Call observe after gating."""

    def __init__(self, mode: str = "QI", window: int = 8):
        if mode not in {"F", "Q", "I", "QI"} or window < 1:
            raise ValueError("未知模式或窗口无效")
        self.mode = mode
        self.history = deque(maxlen=window)

    def scale(self, quality: float | None) -> float:
        if quality is not None and not 0 <= quality <= 1:
            raise ValueError("质量超出 [0,1]")
        q = 1 if quality is None or "Q" not in self.mode else 1 + 3 * (1 - quality) ** 2
        i = (
            1
            if not self.history or "I" not in self.mode
            else (2 + sum(self.history)) / (2 + len(self.history))
        )
        return float(np.clip(q * i, 0.5, 8))

    def observe(self, nis: float | None, dof: int) -> None:
        if nis is None:
            return
        if dof < 1 or nis < 0 or not np.isfinite(nis):
            raise ValueError("新息无效")
        self.history.append(min(nis / dof, 6))
