"""从仓库外使用已安装的库，演示一次差速预测和一次测距测角更新。"""

import numpy as np
from robotics_estimation import cubature, descent, planar


def main():
    x = np.array([0.0, 0.0, 0.0])
    P = np.diag([0.04, 0.04, 0.01])
    v, w = planar.differential(0.4, 0.6, 0.5)
    dt = 0.2
    x, P = cubature.predict(
        x,
        P,
        lambda a: planar.propagate(a, v, w, dt),
        np.diag([1e-4, 1e-4, 1e-5]),
        state_angles=(2,),
    )
    landmark = np.array([2.0, 1.0])
    r = descent.update(
        x,
        P,
        [2.14, 0.39],
        lambda a: planar.observe(a, landmark),
        np.diag([0.1, 0.04]) ** 2,
        lambda a: planar.observation_jacobian(a, landmark),
        angles=(1,),
        state_angles=(2,),
        max_calls=6,
        scaled_tol=0.05,
    )
    if not r.accepted:
        raise RuntimeError(r.reason)
    print("位置（米）与航向（弧度）", np.round(r.mean, 6))
    print("停止原因", r.reason, "观测模型调用", r.model_calls)
    print("协方差对角线", np.diag(r.covariance))


if __name__ == "__main__":
    main()
