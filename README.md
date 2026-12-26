# 机器人状态估计与非线性定位

[研究稿 PDF](docs/study/study.pdf) · [研究结果与适用范围](docs/study/study.md) · [LaTeX 源码](docs/study/study.tex)

迭代值不值得，取决于初始误差和地标几何。在 32 个独立仿真种子、每种子 32 组条件下，归一化回溯把平均位置 RMSE 从 **131.39 mm 降至 113.30 mm**。相对普通 EKF，平均降低 18.09 mm，95% 配对区间为降低 8.69 至 29.48 mm，平均单步耗时增加约 81%。固定四步达到 113.36 mm，两者的均值很接近。

平均值掩盖了重要差异。宽先验且近点重复时，平均降低 67.45 mm。窄先验且地标轮换时，回溯反而增加 0.11 mm。三个可用的真实 UWB 留出序列上，普通 EKF 的三维误差均最低。第四条参考时间冲突，单列补充结果。

[最小示例与模型](docs/planar.md) · [非线性接口](docs/nonlinear.md) · [完整复跑](docs/planar-study.md) · [配对数据](results/planar/pairs.csv) · [分层统计](results/planar/report.json) · [标量与 UWB](docs/secondary.md) · [数值复现差异](docs/replication.md)

在仓库根目录使用 Python 3.11 运行。第一条示例演示接口，最后一条命令重算主结果。

```sh
python -m pip install numpy==2.2.6 .
python -I examples/localize.py
python -m analysis.reproduce results/planar/pairs.csv
```

## 首期研究 · 观测退化时，怎样调整滤波器的信任程度？

[版本记录与附件校验](CHANGELOG.md)

[技术报告](docs/report.md) · [36 秒演示](results/demo.mp4) · [方法与公式](docs/methods.md) · [预注册与修订](docs/protocol.md) · [完整结果](results/summary.json) · [构建和验证](docs/build.md)

模拟位置观测标准差从 0.4 m 升至 0.8 m 时，联合质量与历史新息的 QI 把平均位置 RMSE 从 **0.2420 m 降到 0.2124 m**。8 个配对种子的均值差为 −0.0296 m，95% 重采样区间 [−0.0662, +0.0059] m。仅质量 Q 的均值更低。正常观测下 QI 增加了 0.0115 m 误差。这里的质量标志来自仿真，真实观测中还需验证质量估计是否可靠。

![质量降低时每个种子的误差变化，负值更好](results/paired.png)

## 运行

使用 Python 3.11，在新环境中从仓库根目录执行。依次安装、运行单步示例、核验已归档的逐帧数据并在新目录重做试验。单步输出位置 1.6667 m、速度 1.3333 m/s。复现实验目录须为空缺路径。

```sh
python -m pip install -r requirements.txt .
python -m robotics_estimation
python benchmark.py results --replay
python benchmark.py run-01
python benchmark.py run-01 --replay
python compare.py run-01
```

最后一条命令逐项比对 42 组位置偏差、RMSE、NEES、无效计数、拒绝数及配对统计，跳过依赖硬件负载的耗时。为复现实验，请用锁定的 Windows 环境。其他平台的粒子重采样结果可能因舍入不同而改变，详见[安装、定位失败与跨库接口](docs/reproduce.md)。

## 配对结果

每场景每种方法 8 × 100 步。下表按种子等权平均位置 RMSE（m）。F 固定噪声，Q 用当步质量，I 用过去八次归一化新息，QI 相乘并限幅。四组都用 KF，非线性观测时改用 EKF。更新前用 $S=HP^-H^T+R$ 求解新息的马氏距离平方，超过 9 拒绝。UKF 采用相同门控。PF 使用 2048 粒子与全部有效观测。RTS 用未来观测，单独作离线参考。

| 场景 | F | Q | I | QI | UKF | PF | 离线 RTS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 正常 | .1706 | .1706 | .1821 | .1821 | .1706 | .1673 | .0959 |
| 步长抖动 | .1772 | .1772 | .1878 | .1878 | .1772 | .1770 | .0981 |
| 非线性 | .1124 | .1124 | .1175 | .1175 | .1128 | .1097 | .0583 |
| 质量下降 | .2420 | .2032 | .2288 | .2124 | .2420 | .2154 | .1334 |
| 异常值 | .1797 | .1797 | .1853 | .1853 | .1797 | 1.4164 | .0982 |
| 缺测 | .2665 | .2665 | .2756 | .2756 | .2665 | .2663 | .1058 |

第 43 号种子中 QI 误差增加 0.0598 m。异常场景中 PF 的两帧协方差退化，NEES 无法可靠计算。首次运行在此中断，修订评分后重跑全部组，保留每帧位置误差。质量下降时 F 和 QI 的每维 NEES 均值分别为 1.597、1.035。单线程 i7-14650HX 上两者每步 P50/P95 分别为 339/579 和 334/724 微秒。时间包含 Python 校验和矩阵构造，环境负载会影响结果。

[实验记录](results/manifest.json) · [逐帧数据](results/rows.json.gz) · [来源与实现范围](docs/build.md) · [MIT 许可](LICENSE)
