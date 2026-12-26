"""三阶球面径向容积滤波。平方根接口使用下三角因子 P = L Lᵀ。

仅支持加性噪声。角度以弧度表示，采用单峰分布的局部切空间。
观测更新返回状态、协方差（或因子）、NIS 和是否接纳。
"""

import numpy as np
from . import _array, _cov, _gate, _state, _wrap


def _factor(L, n):
    L = _array(L, (n, n))
    if np.any(np.triu(L, 1)) or np.any(np.diag(L) < 0):
        raise ValueError("需要非负对角的下三角因子")
    return L


def _qr(*blocks):
    # A.T = QR，因此 A A.T = R.T R。统一列符号，使两种实现使用同向点集。
    r = np.linalg.qr(np.hstack(blocks).T, mode="r")
    return _array(r.T * np.where(np.diag(r) < 0, -1.0, 1.0))


def _points(x, L, model, angles):
    x = _array(x)
    if x.ndim != 1:
        raise ValueError("状态必须为向量")
    n = len(x)
    offsets = np.sqrt(n) * _factor(L, n).T
    dx = np.vstack((offsets, -offsets))
    mapped = _array([model(p) for p in x + dx])
    if mapped.ndim != 2:
        raise ValueError("模型须返回一维向量")
    mean = mapped.mean(axis=0)
    for i in angles:
        c = np.exp(1j * mapped[:, i]).mean()
        if abs(c) < 1e-12:
            raise ValueError("圆均值未定义")
        mean[i] = np.angle(c)
    scale = np.sqrt(2 * n)
    return mean, dx.T / scale, _wrap(mapped - mean, angles).T / scale


def sr_predict(x, L, f, Lq, *, state_angles=()):
    """输入状态与过程噪声的下三角因子，返回预测均值与因子。"""
    mean, _, D = _points(x, L, f, state_angles)
    if mean.shape != np.shape(x):
        raise ValueError("运动模型不能改变状态维度")
    return mean, _qr(D, _factor(Lq, len(x)))


def predict(x, P, f, Q, *, state_angles=()):
    """普通 CKF。输入 P 须正定，分解失败直接抛出异常。"""
    x, P = _state(x, P)
    mean, _, D = _points(x, np.linalg.cholesky(P), f, state_angles)
    if mean.shape != x.shape:
        raise ValueError("运动模型不能改变状态维度")
    return _state(mean, D @ D.T + _cov(Q, len(x)))


def _correct(x, p, z, h, r, angles, state_angles, gate, square):
    _gate(gate)
    x = _array(x)
    if x.ndim != 1:
        raise ValueError("状态必须为向量")
    p = (_factor if square else _cov)(p, len(x))
    if z is None:
        return x, p, None, False
    L = p if square else np.linalg.cholesky(p)
    mu, X, Y = _points(x, L, h, angles)
    e = _wrap(_array(z, mu.shape) - mu, angles)
    m = len(mu)
    if square:
        noise = _factor(r, m)
        S = _qr(Y, noise)
        white = np.linalg.solve(S, e)
        nis = float(white @ white)
        K = np.linalg.solve(S.T, np.linalg.solve(S, Y @ X.T)).T
    else:
        noise = _cov(r, m)
        V = Y @ Y.T + noise
        nis = float(e @ np.linalg.solve(V, e))
        K = np.linalg.solve(V, Y @ X.T).T
    if not np.isfinite(nis) or nis < 0:
        raise FloatingPointError("新息统计量无效")
    if nis > gate:
        return x, p, nis, False
    result = _array(_wrap(x + K @ e, state_angles))
    D = X - K @ Y
    if square:
        return result, _qr(D, K @ noise), nis, True
    return result, _cov(D @ D.T + K @ noise @ K.T, len(x)), nis, True


def update(x, P, z, h, R, *, angles=(), state_angles=(), gate=np.inf):
    """普通 CKF 观测更新。angles 指观测向量中的角度下标。"""
    return _correct(x, P, z, h, R, angles, state_angles, gate, False)


def sr_update(x, L, z, h, Lr, *, angles=(), state_angles=(), gate=np.inf):
    """平方根 CKF 观测更新。缺测或门控拒绝时保留先验。"""
    return _correct(x, L, z, h, Lr, angles, state_angles, gate, True)
