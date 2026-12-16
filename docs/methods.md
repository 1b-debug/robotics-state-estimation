# 估计公式与边界 · Equations and limits

The online state is Euclidean. Units follow each input component; for [p,v] these are m and m/s. Use compatible Q, P and R units and time-varying F. All matrices use contiguous float64 at the C boundary. The Python layer checks shapes, finite values and symmetric positive semidefinite covariance. It supplies owned state buffers and treats singular innovations as errors. Do not call the raw pointer ABI on unchecked data.

## Gaussian

预测 $x^-=Fx, P^-=FPF^T+Q$。校正 $d=z-Hx^-,S=HP^-H^T+R$。以 $d^TS^{-1}d$ 门控，超过阈值保留先验。求解 $SK^T=HP^-$，均值增量 $Kd$。Joseph 更新 $P=(I-KH)P^-(I-KH)^T+KRK^T$ 保持对称性。Python 用线性方程求解，C++ 用 LLT。缺测传 None。数值门控不能保证误关联样本总被拒绝。

EKF uses f and h at the mean with analytic or central-difference Jacobians. The equivalent linear observation is Hx + wrap(z − h(x)). UKF uses weights 1/(n+1) at the center, 1/[2(n+1)] on each side of the scaled square-root axes, then transforms and recomputes weighted moments. Sigma points are regenerated after adding Q. Circular observation components use a trigonometric mean and shortest signed difference. A wrapped state manifold, multimodal angular observations and singular innovation inversion are outside the model.

## 质量和新息 · Adaptation

Each track and modality has a separate 8-sample history. The current quality factor is $1+3(1-q)^2$ with q in [0,1]; missing quality gives 1. The innovation factor is $(2+\sum_i \min(6,NIS_i/m_i))/(2+k)$ using k **past** valid residuals and m observed dimensions. The product of enabled factors is clipped to [0.5,8]. F disables both, Q and I enable one each, QI enables both. Scale R before correcting, then store the NIS even on rejection. Missing observations preserve history. After eight normal updates the shock has aged out. Gating and R interact; acceleration model bias and wrong associations also raise NIS. This heuristic cannot identify sensor noise uniquely.

窗口统计仅使用过去，两个单位伪样本缓解冷启动。重现后第一帧仍保留掉线前历史，连续八次有效更新后冲击退出窗口。退化程度只能来自观测质量，严禁向估计器传入未来丢失时刻。专项合成试验提供理想化质量标记，实际系统另行评估。

## 粒子与平滑 · PF and RTS

Bootstrap PF propagates samples through dynamics with process noise, subtracts the maximum log weight before exponentiation, and resamples systematically if $1/\sum w_i^2<N/2$. The callback-free update consumes one finite log likelihood per point; propagation is shown in benchmark.py. Extreme outliers can collapse the cloud. RTS computes $J_k=P_kF_k^T(P_{k+1}^-)^{-1}$ by a solve, then adds $J_k(x^s_{k+1}-x^-_{k+1})$ to the forward mean and $J_k(P^s_{k+1}-P^-_{k+1})J_k^T$ to covariance. **Offline only**.

粒子预测见 benchmark.py 的 trial。重采样后恢复等权，返回重采样前的有效粒子数。平滑器使用未来观测，仅作离线参考。线性滤波密集矩阵计算约为三次复杂度，平滑器保存每时刻的均值与协方差，内存随时长线性增长。
