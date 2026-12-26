# 非线性估计接口与数值约定

开发版本。下列测试验证公式和接口，尚未评定真实轨迹上的精度。

## 可运行示例

```python
import numpy as np
from robotics_estimation import cubature, iterated

x = np.array([1.0])
P = np.array([[1.0]])
z = np.array([4.0])
R = np.array([[0.1]])

def h(a):
    return a**2

r = iterated.update(x, P, z, h, R, max_iter=20, atol=1e-11)
print(r.mean, r.iterations, r.reason)
a, C, nis, ok = cubature.update(x, P, z, h, R)
b, L, nis_sr, ok_sr = cubature.sr_update(
    x, np.linalg.cholesky(P), z, h, np.linalg.cholesky(R)
)
np.testing.assert_allclose(a, b)
np.testing.assert_allclose(C, L @ L.T)
```

这是单步标量例子。平方观测有符号歧义，局部驻点和后验均值可能不同。禁止据此判定迭代次数越多越好。

## 同一观测只使用一次

迭代 EKF 在线性化点 $u$ 计算 $H=Dh(u)$。设先验为 $(x,P)$，增量使用

$$x_{next}=x+PH^T(HPH^T+R)^{-1}[z-h(u)+H(u-x)].$$

每轮固定先验，先验处的 NIS 用于门控。第一次迭代等同普通 EKF。最后一次线性化以 Joseph 形式更新协方差。代码采用线性求解。无解析雅可比时采用局部中心差分。计算代价须包含差分调用。推导见 [Särkkä 与 Svensson 第二版第 7.4 节](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf#page=153)。

返回对象包含 mean、covariance、prior_nis、iterations、reason、accepted。missing 和 rejected 保留先验。converged 表示所有坐标的绝对变化均未超过 atol。建议位置和方向分别给出以米、弧度为单位的容差。atol=None 固定步数。limit 表示达到上限并返回最后修正，统计时单独计数。此处迭代指观测重线性化，与不变 EKF 区分。

## 普通与平方根容积滤波

采用 [Arasaratnam 与 Haykin 的容积滤波方法](https://www.researchgate.net/publication/224471882_Cubature_Kalman_Filters)。对 n 维状态及下三角因子 L，在均值两侧沿 L 的各列取正负 $\sqrt n$ 倍偏移。每点权重 $1/(2n)$。预测和观测更新分别重新采点，确保过程噪声进入观测预测。

普通接口 predict(x,P,f,Q) 和 update(x,P,z,h,R) 使用协方差，采点要求 P 正定。平方根接口 sr_predict(x,L,f,Lq) 和 sr_update(x,L,z,h,Lr) 始终传非负对角下三角因子，满足 $P=LL^T$。不要把方差当成标准差输入。模型返回一维向量，时间间隔、控制和坐标约定由调用者封装在 f 内。仅支持独立加性噪声。

以 X、Y 表示状态和观测的中心化列矩阵，各列已乘权重平方根。转置拼接矩阵做 QR，取上三角因子转置并规范符号。新息因子来自 $[Y,L_r]$，更新因子来自 $[X-KY,KL_r]$。后者直接分解残差与噪声，不需要两大协方差相减。分解失败、奇异求解或圆均值不确定时报告异常，不自动增加噪声。对固定比例的状态和观测维数，稠密矩阵求解及 QR 耗时为三次量级，存储为二次量级，模型调用另计。

两种更新都返回均值、协方差或因子、NIS 和接纳标志。缺测传 None。gate 为新息马氏距离的平方上限。angles 和 state_angles 分别为观测及状态中的角度下标元组，单位弧度。圆均值适用于局部单峰分布。角度跨界使用短弧残差，禁止直接用欧氏差值评价航向。
