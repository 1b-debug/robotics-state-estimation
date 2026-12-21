# 从单次更新到 42 组对照

## 安装与输入

在干净检出根目录用 Python 3.11.7 建立虚拟环境。Windows PowerShell 的示例如下。依赖锁定在 requirements.txt，重绘图表另用 requirements-plot.txt。CPU 双精度，不用 CUDA、PyTorch、ONNX、外部数据或模型权重。试验由 [generate](../benchmark.py) 生成全部输入，种子、噪声、门控和长度见[固定协议](protocol.md)。命令行的 variance 只改变单步示例的测量方差，单位 m²。零、负数和非有限输入都应退出并返回 2。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt .
python -m robotics_estimation --variance 1
python -m pytest -q
python benchmark.py results --replay
```

Linux 激活命令为 `source .venv/bin/activate`。示例预测位置 1 m，测量 2 m，新息方差 3 m²，NIS 为 1/3，增益为 [2/3, 1/3]ᵀ，校正状态为 [5/3, 4/3]ᵀ。按[构建说明](build.md)编译后，在 PowerShell 中执行 `$env:ROBOTICS_ESTIMATION_LIB = (Resolve-Path build/estimation.dll).Path`，再次运行测试和 `python audit.py`。

## 失效案例

按质量场景种子 43 查看[帧记录](../results/rows.json.gz)。索引 59 时真值位置为 8.609 m，F 与 QI 分别估计为 8.131 和 8.133 m。索引 60 时质量标志已恢复，QI 估计仍为 8.119 m，真值为 8.654 m。窗口保留过去的信息。全程 QI 只拒绝一次量测，F 拒绝三次，位置 RMSE 却从 0.2198 m 上升到 0.2796 m。不能仅按拒绝数判断效果。8 个种子的平均收益达到预先规定的 0.02 m 实用门槛，但配对区间包含零。

这条轨迹本身无法分离历史窗口的因果作用。

## 复算口径

- 原始发布表由 fd980f6 生成。压缩包解压后的 SHA-256 见 [manifest](../results/manifest.json)。`--replay` 从每条轨迹重新计算位置 RMSE 并核对汇总。完整复跑再用 compare.py 检查全部数值列，耗时除外。严格复测使用绝对与相对容差 1e−10。近奇异 PF 的 NEES 可能随架构改变，需检查逐帧协方差和无效计数。不要放宽阈值掩盖差异。
- 不要求每个粒子逐一相同。每场景 RTS 的八个耗时样本是按序列长度归一的整段耗时，分位数不能解读为在线帧延迟。
- 仿真实验对所有有值的新息更新统计，包括门控拒绝项。旗舰跟踪器的 [固定实现](https://github.com/1b-debug/robust-multisensor-tracking/blob/f60baff7aeffbafc3cfc023e30a395694d94c87e/fusion.py) 只把通过关联与门控的新息送入历史。其状态按世界系三维位置和速度排列，线性预测、更新使用本库 2d16cc9 的 C++ 路径。合成结果不能代替跟踪实测。
- 该跟踪器按目标和传感器分开记录历史，冻结库版本为 2d16cc962db8e5610643745bef3c0cc247191231，在线过程不用平滑。

## 分发

按 MIT 许可分发原始代码、合成记录与自绘图表和视频。无真实道路数据、模型、编译器二进制、依赖缓存、字体文件或第三方源码包。见[依赖与方法归属](build.md)。
