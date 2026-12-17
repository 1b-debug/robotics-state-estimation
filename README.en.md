# How much should a tracker trust degraded observations?

[中文](README.md) · [Equations](docs/methods.md) · [Protocol and amendment](docs/protocol.md) · [Results](results/summary.json) · [Build and validation](docs/build.md)

When simulated position noise doubled from 0.4 to 0.8 m, combining quality with past innovations reduced mean position RMSE **from 0.2420 to 0.2124 m**. The eight paired differences averaged −0.0296 m with a 95% bootstrap interval of [−0.0662, +0.0059] m. Quality alone had a lower mean error. QI increased clean error by 0.0115 m. The simulator provides an idealized quality flag. Real sensor quality estimation needs separate validation.

![Paired RMSE differences under reduced quality, negative favors QI](results/paired.png)

## Reproduce

From the repository root in a fresh Python 3.11 environment, install, run one update, replay the archived experiment and run all trials into a new directory. Expected state after one update is 1.6667 m and 1.3333 m/s.

```sh
python -m pip install -r requirements.txt .
python -m robotics_estimation
python benchmark.py results --replay
python benchmark.py run-01
python benchmark.py run-01 --replay
python compare.py run-01
```

The final command checks all 42 rows for bias, RMSE, NEES, invalid counts and rejections, plus paired statistics. Timing varies with system load and is excluded. Use the pinned Windows environment for strict replay. Floating-point differences on other platforms can change particle resampling. See [setup, failure analysis and integration](docs/reproduce.md).

## Paired results

Each scenario and method has 8 × 100 steps. Cells are seed-mean position RMSE in metres. F fixes measurement noise, Q uses current quality, I uses eight prior normalized innovations and QI clips their combined scale. These use KF with EKF for nonlinear observations. The squared innovation distance is computed using $S=HP^-H^T+R$ and gated at 9, including UKF. PF uses 2048 particles and all available observations. RTS uses future observations as an offline reference.

| Scenario | F | Q | I | QI | UKF | PF | RTS offline |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | .1706 | .1706 | .1821 | .1821 | .1706 | .1673 | .0959 |
| Jitter | .1772 | .1772 | .1878 | .1878 | .1772 | .1770 | .0981 |
| Nonlinear | .1124 | .1124 | .1175 | .1175 | .1128 | .1097 | .0583 |
| Reduced quality | .2420 | .2032 | .2288 | .2124 | .2420 | .2154 | .1334 |
| Outliers | .1797 | .1797 | .1853 | .1853 | .1797 | 1.4164 | .0982 |
| Missing | .2665 | .2665 | .2756 | .2756 | .2665 | .2663 | .1058 |

Seed 43 regressed by 0.0598 m with QI. In the outlier case two PF covariances collapsed, rendering NEES unreliable. The first run halted. All groups were rerun after the scoring amendment, retaining every position error. Under reduced quality the average NEES per dimension was 1.597 for F and 1.035 for QI. On a single BLAS thread on an i7-14650HX, F and QI had P50/P95 step times of 339/579 and 334/724 µs, including Python validation and matrix construction. Timing is load-sensitive.

[Manifest](results/manifest.json) · [Frame data](results/rows.json.gz) · [Sources and contributions](docs/build.md) · [MIT](LICENSE)

1b-debug specified the study scope and acceptance criteria. Codex assisted with Python and C++ implementation, experimental runs, analysis and documentation.
