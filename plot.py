"""Render paired differences using the published summary."""

from pathlib import Path
import json
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
data = json.loads(Path("results/summary.json").read_bytes())["paired"]
delta = data["differences_m"]
fig, ax = plt.subplots(figsize=(8.3, 3.6), layout="constrained")
ax.axhline(0, color="#27354b", linewidth=1)
ax.bar(
    range(40, 48),
    delta,
    color=["#107667" if d < 0 else "#bd4d2c" for d in delta],
    width=0.65,
)
for seed, d in enumerate(delta, 40):
    ax.text(
        seed,
        d + (0.006 if d > 0 else -0.006),
        f"{d:+.3f}",
        ha="center",
        va="bottom" if d > 0 else "top",
        fontsize=9,
    )
ax.set(
    ylim=(-0.14, 0.095),
    xticks=range(40, 48),
    xlabel="配对仿真种子",
    ylabel="位置 RMSE 差（米）",
)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title(
    "观测质量下降时，联合调节 QI 与固定噪声 F 的误差差值（QI 减 F）",
    loc="left",
    weight="bold",
)
fig.savefig("results/paired.png", dpi=160)
