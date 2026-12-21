# 版本记录

## v1.1.0 · 状态估计

基线为 v1.0.0，提交 `31c5add6c72595caa97ca32027784683eb5fe295`。

新增中文误差分析与演示，保留原始帧回放及汇总接口。Git 标签追踪整仓的代码、报告和实验记录。[Python 包配置](pyproject.toml) 中的 robotics-estimation 仍为 0.1.0，包版本单独管理。

### 离线复核

按[首页](README.md)配置环境，在仓库根目录运行以下命令。

```bash
python -B benchmark.py results --replay
```

逐帧复核汇总。观测噪声增大时，QI 将位置 RMSE 从 0.2420 米降至 0.2124 米，八个配对种子的差值区间跨零。正常观测下误差增加，仿真质量标志仍需在真实观测中验证。

### 报告与演示文件

下表列出仓内文件的 SHA-256。Markdown 按 UTF-8 和 LF 换行计算，二进制文件按原始字节计算。

| 文件 | SHA-256 |
|---|---|
| [docs/report.md](docs/report.md) | `a0e601031476426aa45226da13001d6513dee0374ed4c6b4600f305e712f8dc8` |
| [results/demo.mp4](results/demo.mp4) | `a69aa46f357810dd224628d770eb5677c7b8e65fd0bd0127d10311dde0296382` |

项目采用 MIT 许可，依赖项各自适用原条款。详见[许可与来源](LICENSE)。
