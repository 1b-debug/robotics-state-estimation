"""带回溯线搜索的迭代 EKF，按 Skoglund 等 (2015) 式 27 计算方向。"""

from dataclasses import dataclass
import numpy as np
from . import _array, _state, _cov, _gate, _wrap, update as linear_update


@dataclass(frozen=True)
class Fit:
    mean: np.ndarray
    covariance: np.ndarray
    prior_nis: float | None
    reason: str
    costs: tuple[float, ...]
    steps: tuple[float, ...]
    model_calls: int
    jacobian_calls: int

    @property
    def accepted(self):
        return self.reason in ("converged", "limit") or bool(self.steps)


def update(
    x,
    P,
    z,
    h,
    R,
    dh,
    *,
    angles=(),
    state_angles=(),
    max_iter=5,
    halvings=4,
    atol=1e-8,
    gate=np.inf,
    max_calls=None,
    scaled_tol=None,
):
    """要求正定先验与观测噪声、解析雅可比。max_calls 限制 h 的总调用数。

    返回最后的下降点及其局部协方差。首次方向未下降则保留先验。
    正常收敛即使零位移也要计入该次观测信息。
    """
    if scaled_tol is not None and (not np.isfinite(scaled_tol) or scaled_tol < 0):
        raise ValueError("归一化停止阈值必须为有限非负数")
    x, P = _state(x, P)
    _gate(gate)
    if (
        type(max_iter) is not int
        or max_iter < 1
        or type(halvings) is not int
        or not 0 <= halvings <= 52
    ):
        raise ValueError("迭代上限或回溯次数无效")
    if max_calls is None:
        max_calls = 1 + max_iter * (halvings + 1)
    if type(max_calls) is not int or max_calls < 1:
        raise ValueError("观测调用预算必须为正整数")
    tol = np.broadcast_to(_array(atol), x.shape)
    if np.any(tol < 0):
        raise ValueError("收敛阈值不能为负")
    if z is None:
        return Fit(x, P, None, "missing", (), (), 0, 0)
    z = _array(z)
    if z.ndim != 1:
        raise ValueError("观测必须为向量")
    R = _cov(R, len(z))
    Lp, Lr = np.linalg.cholesky(P), np.linalg.cholesky(R)
    calls = 0
    derivatives = 0

    def evaluate(u):
        nonlocal calls
        calls += 1
        residual = _wrap(z - _array(h(u), z.shape), angles)
        a = np.linalg.solve(Lp, _wrap(u - x, state_angles))
        b = np.linalg.solve(Lr, residual)
        value = float((a @ a + b @ b) / 2)
        if not np.isfinite(value):
            raise FloatingPointError("目标函数不是有限值")
        return residual, value

    def linearize(u, residual):
        nonlocal derivatives
        derivatives += 1
        H = _array(dh(u), (len(z), len(x)))
        pseudo = residual + H @ (x + _wrap(u - x, state_angles))
        return linear_update(x, P, pseudo, H, R, gate if derivatives == 1 else np.inf)

    u = x.copy()
    residual, cost = evaluate(u)
    costs = [cost]
    steps = []
    target, C, nis, ok = linearize(u, residual)
    if not ok:
        return Fit(x, P, nis, "rejected", tuple(costs), (), calls, derivatives)
    reason = "limit"
    for _ in range(max_iter):
        direction = _wrap(target - u, state_angles)
        if np.all(np.abs(direction) <= tol):
            reason = "converged"
            break
        if steps and scaled_tol is not None:
            # C 是当前线性化点的局部后验协方差。至少完成一步才允许提前停止。
            relative = np.linalg.solve(np.linalg.cholesky(C), direction)
            if np.linalg.norm(relative) <= scaled_tol:
                reason = "scaled"
                break
        for j in range(halvings + 1):
            if calls >= max_calls:
                reason = "budget"
                break
            alpha = 2.0 ** (-j)
            candidate = _wrap(u + alpha * direction, state_angles)
            new_residual, new_cost = evaluate(candidate)
            if new_cost < cost:
                steps.append(alpha)
                costs.append(new_cost)
                u, residual, cost = candidate, new_residual, new_cost
                target, C, _, _ = linearize(u, residual)
                break
        else:
            reason = "no_descent"
        if reason != "limit":
            break
    if not steps and reason != "converged":
        C = P
    return Fit(u, C, nis, reason, tuple(costs), tuple(steps), calls, derivatives)
