"""迭代扩展卡尔曼滤波（非不变 EKF）。先验固定，每次只更换观测线性化点。"""

from dataclasses import dataclass
import numpy as np
from . import _array, _state, _gate, _wrap, jacobian, update as linear_update


@dataclass(frozen=True)
class Correction:
    mean: np.ndarray
    covariance: np.ndarray
    prior_nis: float | None
    iterations: int
    reason: str

    @property
    def accepted(self):
        return self.reason in {"converged", "limit"}


def update(
    x,
    P,
    z,
    h,
    R,
    dh=None,
    *,
    angles=(),
    state_angles=(),
    gate=np.inf,
    max_iter=5,
    atol=1e-8,
):
    """门控只在先验处判定。atol 为各状态坐标的绝对容差，可传标量或向量。

    atol=None 强制固定迭代次数。limit 表示返回最后一次修正，未宣称收敛。
    协方差来自生成所返回均值的最后一次线性化，采用 Joseph 形式。
    """
    x, P = _state(x, P)
    _gate(gate)
    if type(max_iter) is not int or max_iter < 1:
        raise ValueError("迭代上限必须为正整数")
    if atol is not None:
        atol = np.broadcast_to(_array(atol), x.shape)
        if np.any(atol < 0):
            raise ValueError("迭代容差不能为负")
    if z is None:
        return Correction(x, P, None, 0, "missing")
    z = _array(z)
    if z.ndim != 1:
        raise ValueError("观测必须为向量")
    point = x.copy()
    for step in range(1, max_iter + 1):
        y = _array(h(point), z.shape)
        H = (
            jacobian(lambda u: _wrap(_array(h(u), z.shape) - y, angles), point)
            if dh is None
            else dh(point)
        )
        H = _array(H, (len(z), len(x)))
        offset = _wrap(point - x, state_angles)
        pseudo = _wrap(z - y, angles) + H @ (x + offset)
        mean, C, nis, ok = linear_update(
            x, P, pseudo, H, R, gate if step == 1 else np.inf
        )
        if step == 1:
            initial = nis
            if not ok:
                return Correction(x, P, nis, step, "rejected")
        mean = _wrap(mean, state_angles)
        if atol is not None and np.all(
            np.abs(_wrap(mean - point, state_angles)) <= atol
        ):
            return Correction(mean, C, initial, step, "converged")
        point = mean
    return Correction(point, C, initial, max_iter, "limit")
