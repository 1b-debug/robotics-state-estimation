"""平面位姿 [x 米, y 米, 航向弧度]。x 轴为航向零点，逆时针为正。"""

import numpy as np
from . import _array, _wrap


def _increment(pose, speed, yaw_rate, dt):
    pose = _array(pose, (3,))
    speed, yaw_rate, dt = _array([speed, yaw_rate, dt], (3,))
    if dt <= 0:
        raise ValueError("时间步必须为正")
    half = yaw_rate * dt / 2
    chord = speed * dt * np.sinc(half / np.pi)
    mid = pose[2] + half
    return np.array([chord * np.cos(mid), chord * np.sin(mid), 2 * half])


def propagate(pose, speed, yaw_rate, dt):
    """恒车体纵向速度和角速度下的精确积分，允许倒车。"""
    return _wrap(pose + _increment(pose, speed, yaw_rate, dt), (2,))


def transition_jacobian(pose, speed, yaw_rate, dt):
    """局部切空间内，对初始位姿求导。"""
    dx, dy, _ = _increment(pose, speed, yaw_rate, dt)
    return np.array([[1.0, 0.0, -dy], [0.0, 1.0, dx], [0.0, 0.0, 1.0]])


def differential(left, right, track):
    """左右轮地面线速度 m/s 和轮距 m 转为轮轴中心纵向速度、角速度。"""
    left, right, track = _array([left, right, track], (3,))
    if track <= 0:
        raise ValueError("轮距必须为正")
    return (left + right) / 2, (right - left) / track


def bicycle(speed, steering, wheelbase):
    """后轴中心速度、前轮转角和轴距转换，假定无侧滑。"""
    speed, steering, wheelbase = _array([speed, steering, wheelbase], (3,))
    if wheelbase <= 0 or abs(steering) >= np.pi / 2:
        raise ValueError("轴距须为正，转角绝对值须小于 π/2")
    return speed, speed * np.tan(steering) / wheelbase


def _relative(pose, landmark):
    x, y, heading = _array(pose, (3,))
    dx, dy = _array(landmark, (2,)) - [x, y]
    r = np.hypot(dx, dy)
    if r <= 1e-10:
        raise ValueError("与地标重合，方位不可辨")
    return dx, dy, r, heading


def observe(pose, landmark):
    """已知世界系地标，返回距离和相对方位，观测角度下标为 1。"""
    dx, dy, r, heading = _relative(pose, landmark)
    return _wrap(np.array([r, np.arctan2(dy, dx) - heading]), (1,))


def observation_jacobian(pose, landmark):
    dx, dy, r, _ = _relative(pose, landmark)
    return np.array([[-dx / r, -dy / r, 0.0], [dy / r**2, -dx / r**2, -1.0]])
