# 从单次更新到 42 组对照 / From one update to 42 comparisons

## 安装与输入 / Setup

在干净检出根目录用 Python 3.11.7 建立虚拟环境。Windows PowerShell 的示例如下。依赖锁定在 requirements.txt，重绘图表另用 requirements-plot.txt。CPU 双精度，不用 CUDA、PyTorch、ONNX、外部数据或模型权重。试验由 [generate](../benchmark.py) 生成全部输入，种子、噪声、门控和长度见[固定协议](protocol.md)。命令行的 variance 只改变单步示例的测量方差，单位 m²。零、负数和非有限输入都应退出并返回 2。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt .
python -m robotics_estimation --variance 1
python -m pytest -q
python benchmark.py results --replay
```

Use a fresh checkout and Python 3.11.7. On Linux use `source .venv/bin/activate` for the activation step. The CPU-only study generates all inputs locally. No training or downloads of model weights are involved. For the demo the predicted position is 1 m. The measured value is 2 m and the innovation variance is 3 m², giving NIS 1/3. The gain is [2/3, 1/3]ᵀ, so the corrected state is [5/3, 4/3]ᵀ. The optional [native build](build.md) enables one additional parity test. Set the library variable before running pytest. For example, after a single-configuration Windows build use `$env:ROBOTICS_ESTIMATION_LIB = (Resolve-Path build/estimation.dll).Path`.

## 失效案例 / Failure case

按质量场景种子 43 查看[帧记录](../results/rows.json.gz)。索引 59 时真值位置为 8.609 m，F 与 QI 分别估计为 8.131 和 8.133 m。索引 60 时质量标志已恢复，QI 估计仍为 8.119 m，真值为 8.654 m。窗口保留过去的信息。全程 QI 只拒绝一次量测，F 拒绝三次，位置 RMSE 却从 0.2198 m 上升到 0.2796 m。不能仅按拒绝数判断效果。8 个种子的平均收益达到预先规定的 0.02 m 实用门槛，但配对区间包含零。

In the reduced-quality run at seed 43, QI rejected one observation and F rejected three. The smaller rejection count coincided with worse RMSE, 0.2796 m against 0.2198 m. At index 60 the quality flag returned to normal, yet the QI position estimate was 8.119 m against 8.654 m truth. This observation alone cannot isolate the effect of history. Across eight paired seeds the mean gain exceeded 0.02 m, but the interval includes zero.

## 复算口径 / Verification scope

- 原始发布表由 fd980f6 生成。压缩包解压后的 SHA-256 见 [manifest](../results/manifest.json)。`--replay` 从每条轨迹重新计算位置 RMSE 并核对汇总。完整复跑再用 compare.py 检查全部数值列，耗时除外。严格复测使用绝对与相对容差 1e−10。近奇异 PF 的 NEES 可能随架构改变，需检查逐帧协方差和无效计数。不要放宽阈值掩盖差异。
- The strict check uses absolute and relative tolerances of 1e−10 with pinned inputs, environment and seeds. A platform-dependent PF failure needs inspection of the underlying trajectories, especially collapsed covariances. PF method comparisons use many seeds, as explained in the protocol. The check does not require exact equality of individual particles. The eight RTS timing samples per scenario are whole-pass times normalized by sequence length. Their percentiles describe runs, not online frame latency.
- 仿真实验对所有有值的新息更新统计，包括门控拒绝项。旗舰跟踪器的 [固定实现](https://github.com/1b-debug/robust-multisensor-tracking/blob/f60baff7aeffbafc3cfc023e30a395694d94c87e/fusion.py) 只把通过关联与门控的新息送入历史。其状态按世界系三维位置和速度排列，线性预测、更新使用本库 2d16cc9 的 C++ 路径。合成结果不能代替跟踪实测。
- The synthetic benchmark retains rejected innovations. The integrated tracker records only accepted ones, with separate histories for each track and sensor. Its frozen library revision is 2d16cc962db8e5610643745bef3c0cc247191231. The six-component state contains world position and velocity. No smoothing enters the online tracker.

## 分发 / Distribution

The MIT repository contains original code, simulated records and a plot generated from those records. Compiler binaries, package caches, environments, native builds and third-party source archives are excluded. See [dependency licenses and method credits](build.md). 本仓库不含真实道路数据或模型，也不分发依赖包与本机构建目录。
