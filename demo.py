"""从公开记录生成无声中文演示与配对图。"""

import gzip
import json
import os
from pathlib import Path
import subprocess
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont

root = Path("results")
summary = json.loads((root / "summary.json").read_bytes())
run = json.loads(gzip.decompress((root / "rows.json.gz").read_bytes()))["quality"]["43"]
colors = ["#fcb36b", "#63e1d1"]
white = "#f4f7fa"
gray = "#adbed4"
bg = "#0e2036"
grid = "#29415d"


@lru_cache(None)
def font(size):
    return ImageFont.truetype(os.environ.get("CJK_FONT", "msyh.ttc"), size)


def frame(n):
    im = Image.new("RGB", (1280, 720), bg)
    d = ImageDraw.Draw(im)

    def label(x, y, s, size=26, color=white, anchor="lm"):
        f = font(size)
        a, b, c, e = d.textbbox((x, y), s, font=f, anchor=anchor)
        assert 0 <= a < c <= 1280 and 0 <= b < e <= 720
        d.text((x, y), s, font=f, fill=color, anchor=anchor)

    section = min(5, n // 60)
    label(
        64,
        54,
        "状态估计    /    一维运动仿真                                        8 个种子   ×   100 步",
        24,
        gray,
    )
    label(1210, 54, f"0{section + 1}   /   06", 24, colors[1], "rm")
    title = [
        "观测噪声翻倍，滤波器该信多少？",
        "降权能减少误差吗？",
        "拒绝更少，误差却更大",
        "逐个种子看，收益并不稳定",
        "只看质量标记，平均误差最低",
        "适用范围取决于质量标记",
    ][section]
    label(64, 125, title, 44)
    if section < 3:
        label(64, 205, "种子 43    /    位置误差（米）", 27, gray)
        label(660, 205, "固定噪声 F", 27, colors[0])
        label(890, 205, "质量与历史新息 QI", 27, colors[1])

        def x(i):
            return 140 + 10 * i

        def y(v):
            return 405 - 210 * v

        d.rectangle((x(30), 250, x(60), 560), fill="#303953")
        for v in [-0.5, 0, 0.5]:
            d.line((140, y(v), 1130, y(v)), fill=gray if not v else grid, width=2)
            label(120, y(v), str(v), 23, gray, "rm")
        for i in [0, 30, 60, 99]:
            label(x(i), 584, str(i), 23, gray, "mm")
        label(1200, 584, "帧", 22, gray)
        upto = min(100, 2 + int(n * 0.76))
        for method, color in zip(["F", "QI"], colors):
            points = [
                (x(i), y(state[0] - run["frames"][i][3][0]))
                for i, state in enumerate(run["methods"][method]["states"][:upto])
            ]
            assert all(244 < py < 560 for _, py in points)
            d.line(points, fill=color, width=4)
            a, b = points[-1]
            d.ellipse((a - 6, b - 6, a + 6, b + 6), fill=color)
    elif section == 3:
        label(64, 205, "位置 RMSE 差（米）    /    QI 减 F，负值表示误差降低", 26, gray)
        d.line((75, 355, 1205, 355), fill=gray, width=2)
        for i, v in enumerate(summary["paired"]["differences_m"]):
            a = 150 + 140 * i
            b = 355 - 1450 * v
            col = colors[int(v < 0)]
            d.rectangle((a - 35, min(355, b), a + 35, max(355, b)), fill=col)
            label(a, b + (25 if v < 0 else -25), f"{v:+.3f}", 23, col, "mm")
            label(a, 580, f"种子 {40 + i}", 23, gray, "mm")
    else:
        label(64, 205, "平均位置 RMSE（米）    /    每个种子等权", 26, gray)
        for j, (key, name) in enumerate(
            [
                ("F", "固定噪声"),
                ("I", "历史新息"),
                ("QI", "联合调节"),
                ("Q", "质量标记"),
            ]
        ):
            a = 283 + j * 83
            label(66, a, name, 29)
            for k, case in enumerate(["clean", "quality"]):
                v = summary[case][key]["rmse_m"]
                b = a + 36 * k - 18
                col = colors[k]
                c = 252 + 2650 * v
                d.rectangle((252, b - 10, c, b + 10), fill=col)
                label(c + 16, b, f"{v:.4f}", 23, col)
        label(1024, 263, "正常", 27, colors[0])
        label(1024, 303, "短时退化", 27, colors[1])
    captions = [
        "阴影内第 30 至 59 帧，观测标准差从 0.4 米升至 0.8 米。",
        "QI 用当前质量和过去八次新息调节观测方差，质量恢复后仍保留历史。",
        "这次 QI 只拒绝 1 次观测，F 拒绝 3 次。QI 的位置 RMSE 却高了 0.060 米。",
        "8 组中有 6 组改善。均差为 −0.0296 米，95% 配对重采样区间跨零。",
        "退化时仅看质量的误差为 0.2032 米。正常时加入历史反而增加了误差。",
        "仿真直接提供准确的质量标记。真实传感器能否给出这样的标记仍需验证。",
    ]
    d.rectangle((0, 620, 1280, 719), fill="#152e4b")
    label(640, 667, captions[section], 29, white, "mm")
    d.rectangle((0, 714, 1280 * (n + 1) / 360, 719), fill=colors[1])
    return im


if __name__ == "__main__":
    cmd = [
        os.environ.get("FFMPEG", "ffmpeg"),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "10",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "results/demo.mp4",
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for n in range(360):
            proc.stdin.write(frame(n).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("视频编码失败")
