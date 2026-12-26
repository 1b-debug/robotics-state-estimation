"""RoboLoc-G，Zenodo 15857197。原始数据不随仓库分发。只读开发序列。"""

import csv
import hashlib
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile
import numpy as np

DEVELOPMENT = ("still", "circle", "zigzag1", "zigzag2")
CHECKSUMS = {
    "GROUND_TRUTH.zip": "d020ecff8776b7fa19c26b45bcef2752c88b6dc13078c0add65ed95174144ba2",
    "SENSORS_MEASUREMENTS_CSV.zip": "c2a2db71091cce0192c97d38a7b9967b43bde6306c56521a56b59716a1c62c93",
}
# 发布者的 gantry 坐标表以厘米为单位。仅用 UWB，保留各锚点高度。
ANCHORS = {
    k: np.array(p) / 100
    for k, p in {
        0x685A: (120.92, -72.95, -84.8),
        0x6867: (308.24, -71.36, -213.3),
        0x685B: (-38.97, 330.65, -12.5),
        0x687C: (40.95, 563.0, -12.5),
        0x686F: (555.20, 203.36, -12.5),
    }.items()
}


def interpolate(times, xyz, at):
    times = np.asarray(times, dtype=float)
    at = np.asarray(at, dtype=float)
    xyz = np.asarray(xyz, dtype=float)
    if (
        times.ndim != 1
        or at.ndim != 1
        or times.size < 2
        or xyz.shape != (len(times), 3)
    ):
        raise ValueError("参考数组形状不一致")
    if not all(np.isfinite(v).all() for v in (times, xyz, at)) or np.any(
        np.diff(times) <= 0
    ):
        raise ValueError("轨迹须为有限值且参考时间严格递增")
    valid = (at >= times[0]) & (at <= times[-1])
    positions = np.full((len(at), 3), np.nan)
    for axis in range(3):
        positions[valid, axis] = np.interp(at[valid], times, xyz[:, axis])
    return valid, positions


def table(path, name):
    with ZipFile(path) as archive, archive.open(name) as f:
        return list(csv.DictReader(TextIOWrapper(f, encoding="utf-8-sig")))


class Dataset:
    def __init__(self, folder):
        self.folder = Path(folder)
        for name, expected in CHECKSUMS.items():
            with (self.folder / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError("文件摘要不符 " + name)

    def load(self, take):
        if take not in DEVELOPMENT:
            raise ValueError("此入口只接受开发序列")
        return self._read(take)

    def _read(self, take):
        gt = table(
            self.folder / "GROUND_TRUTH.zip",
            f"GROUND_TRUTH/{take}_ground_truth_gantry.csv",
        )
        raw = table(
            self.folder / "SENSORS_MEASUREMENTS_CSV.zip",
            f"SENSORS_MEASUREMENTS_CSV/UWB_FTM_IMU/{take}/gtec-uwb-ranging-pozyx.csv",
        )
        ids = np.array([int(v["anchor_id"]) for v in raw])
        if set(ids) - ANCHORS.keys() or any(int(v["tag_id"]) != 0 for v in raw):
            raise ValueError("未登记的标签或锚点")
        ns = np.array([int(v["timestamp"]) for v in raw], dtype=np.int64)
        if np.any(np.diff(ns) < 0):
            raise ValueError("测距时间倒退")
        epoch = int(ns[0] // 10**9)
        t = (ns - epoch * 10**9) / 1e9
        ranges = np.array([float(v["range"]) for v in raw]) / 1000
        if not np.isfinite(ranges).all() or np.any(ranges <= 0):
            raise ValueError("无效测距")
        ref_t = np.array([float(v["time"]) - epoch for v in gt])
        ref_xyz = (
            np.array([[float(v["UWB_tag." + a]) for a in "XYZ"] for v in gt]) / 1000
        )
        valid, reference = interpolate(ref_t, ref_xyz, t)
        return (
            (t, ids, ranges),
            (valid, reference),
            dict(
                epoch=epoch,
                ref_start=ref_t[0],
                ref_stop=ref_t[-1],
                ref_count=len(gt),
                max_gap_s=float(np.max(np.diff(ref_t))),
                raw_count=len(t),
                before=int(np.sum(t < ref_t[0])),
                after=int(np.sum(t > ref_t[-1])),
                overlap=int(valid.sum()),
            ),
        )


def inspect(folder):
    data = Dataset(folder)
    for name in DEVELOPMENT:
        (t, ids, ranges), (valid, ref), info = data.load(name)
        print(name, info)
        for k, anchor in ANCHORS.items():
            use = (ids == k) & valid
            residual = ranges[use] - np.linalg.norm(ref[use] - anchor, axis=1)
            print(
                hex(k),
                len(residual),
                np.round(np.quantile(residual, [0.05, 0.5, 0.95]), 4),
            )


if __name__ == "__main__":
    import sys

    inspect(sys.argv[1])
