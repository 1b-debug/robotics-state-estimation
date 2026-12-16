# 构建与来源 · Build and provenance

The CPU demo and all simulated cases need only NumPy at runtime and no external data. Use Python 3.11 and an isolated environment with the commands in the README. The output directory must be new. Use the shorter replay to check SHA-256 on the decompressed frame archive, recompute position RMSE from states and truth, and check every summary aggregate. The original raw protocol bytes, including Windows line endings, are preserved in [protocol.md.gz](../results/protocol.md.gz). The manifest identifies the code run. Its first-step timings include process-local initialization. RTS timing is the backward pass divided by sequence length. Each scenario uses a separate warm-up seed (39). Per-frame timings vary. A full reference run took 16.74 s on Windows build 26200, i7-14650HX, one BLAS thread. Storage for raw JSON is approximately 5.2 MB.

## Native code

CMake fetches [Eigen 3.4.0](https://gitlab.com/libeigen/eigen/-/tree/3.4.0) (MPL-2.0 for the included dense headers) and [GoogleTest 1.15.2](https://github.com/google/googletest/tree/v1.15.2) (BSD-3-Clause) with SHA-256 pins. For an offline build supply extracted archives as FETCHCONTENT_SOURCE_DIR_EIGEN and FETCHCONTENT_SOURCE_DIR_GOOGLETEST cache paths. With a C++17 compiler, Ninja and CMake in PATH:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

Set ROBOTICS_ESTIMATION_LIB to the absolute path of build/estimation.dll on Windows or build/estimation.so on Linux. The reference Windows build used Zig 0.13.0 as Clang 18.1.6, CMake 3.31.6 and Ninja 1.11.1.4. Pass wrappers for zig cc, zig c++ and zig ar via CMAKE_C_COMPILER, CMAKE_CXX_COMPILER and CMAKE_AR on the **first** configure. Reconfigure in a new build tree when switching tools. The initial Windows build lacked an archiver, which prevented GoogleTest linking. The clean build passed after specifying zig ar. The compiler ABI probe warned that the default GNU install directory was unknown; the target binary was validated by direct invocation.

```sh
python -m robotics_estimation --backend cpp
python -m pytest -q
ruff check .
ruff format --check .
```

The cpp parity test skips when the variable is absent. CI sets it. The suite checks scalar updates, multidimensional information-form solutions, gates, singular and near-singular covariances, nonlinear reductions, angular wrapping, adaptive history, resampling and offline smoothing. Negative input check: `python -m robotics_estimation --variance -1` must return exit code 2. To regenerate the chart install requirements-plot.txt and run `python plot.py`. A replay is independent of plotting, compilers and GPU libraries.

## 方法归属 · Credits

线性滤波、无迹变换、序贯重要性重采样与平滑属于经典算法。本项目在 Python 中实现全部方法，C++ 独立实现线性预测与 Joseph 校正，Eigen 和 [NumPy](https://numpy.org/)（BSD-3-Clause）提供矩阵运算。新息与质量组合是有界启发式规则。编译时下载第三方依赖，仓库包含自身代码与生成的仿真数据。代码、测试和协议起点 658d479，修订实验 fd980f6。Codex 协助实现、测试、运行、写作。用户提供任务设计与验收要求。

Foundational references: [Kalman, 1960](https://doi.org/10.1115/1.3662552), [Julier & Uhlmann, 2004](https://doi.org/10.1109/JPROC.2003.823141), [Gordon et al., 1993](https://doi.org/10.1049/ip-f-2.1993.0015), [Rauch et al., 1965](https://doi.org/10.2514/3.3166). Plotting uses [Matplotlib](https://matplotlib.org/stable/project/license.html). Test and packaging dependencies are pinned separately from the public Python package's runtime range.
