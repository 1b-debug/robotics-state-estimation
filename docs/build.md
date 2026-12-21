# 构建与来源

运行时只需 NumPy。按首页命令用 Python 3.11 创建独立环境。回放会检查解压后帧记录及汇总的 SHA-256，复算位置 RMSE 与各列汇总。历史协议字节保留在提交 31c5add6 的 results/protocol.md.gz，含 Windows 换行。本版中文译文摘要不同，数值协议未变。每场景以种子 39 预热，另记首次调用。RTS 计时为反向遍历时间除以轨迹长度。原始运行约 16.74 秒（Windows 26200，i7-14650HX，单 BLAS 线程），未压缩记录约 5.2 MB。

## 原生构建

CMake 按 SHA-256 校验 [Eigen 3.4.0](https://gitlab.com/libeigen/eigen/-/tree/3.4.0)（所用稠密头文件 MPL-2.0）与 [GoogleTest 1.15.2](https://github.com/google/googletest/tree/v1.15.2)（BSD-3-Clause）。离线时用 FETCHCONTENT_SOURCE_DIR_EIGEN 和 FETCHCONTENT_SOURCE_DIR_GOOGLETEST 指定已解压源码。使用 C++17 编译器、Ninja 和 CMake。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

把 ROBOTICS_ESTIMATION_LIB 设为 build/estimation.dll 或 Linux 的 build/estimation.so 的绝对路径。原 Windows 构建使用 Zig 0.13.0（Clang 18.1.6）、CMake 3.31.6 和 Ninja 1.11.1.4。首次配置需通过 CMAKE_C_COMPILER、CMAKE_CXX_COMPILER 和 CMAKE_AR 指定 zig cc、zig c++、zig ar 的包装脚本。更换工具须用新构建目录。早期缺少归档器导致链接失败，补齐后通过，默认 GNU 安装目录探测警告未阻止运行。

```sh
python -m robotics_estimation --backend cpp
python -m pytest -q
ruff check .
ruff format --check .
```

未设置变量时 pytest 跳过 C++ 对照。测试覆盖标量校正、多维信息形式解、门控、奇异与近奇异矩阵、非线性退化、角度、历史窗口、重采样与平滑。负例 `python -m robotics_estimation --variance -1` 应退出并返回 2。安装 requirements-plot.txt 后用 `python plot.py` 重绘图表，需微软雅黑或可用的中文字体。回放不需要编译器、绘图或 GPU。

## 方法归属

线性滤波、无迹变换、序贯重要性重采样与平滑属于经典算法。本项目在 Python 中实现全部方法，C++ 独立实现线性预测与 Joseph 校正，Eigen 和 [NumPy](https://numpy.org/)（BSD-3-Clause）提供矩阵运算。新息与质量组合是有界启发式规则。编译时下载第三方依赖，仓库包含自身代码与生成的仿真数据。代码、测试和协议起点 658d479，修订实验 fd980f6。

基础文献见 [Kalman, 1960](https://doi.org/10.1115/1.3662552), [Julier & Uhlmann, 2004](https://doi.org/10.1109/JPROC.2003.823141), [Gordon et al., 1993](https://doi.org/10.1049/ip-f-2.1993.0015), [Rauch et al., 1965](https://doi.org/10.2514/3.3166)。制图使用 [Matplotlib](https://matplotlib.org/stable/project/license.html)。测试依赖与打包依赖分别锁定。
