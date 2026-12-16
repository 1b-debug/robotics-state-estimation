"""Run preregistered longitudinal estimation study on CPU."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import argparse
import hashlib
import gzip
import json
import platform
import subprocess
import sys
from time import perf_counter_ns
from datetime import datetime, timezone
import numpy as np
import robotics_estimation as e


def generate(case: str, seed: int) -> list:
    rng = np.random.default_rng(seed)
    truth = np.array([5.0, 1.0])
    frames = []
    for k in range(100):
        dt = float(rng.uniform(0.05, 0.2)) if case == "jitter" else 0.1
        truth = (
            truth
            + np.array([dt * truth[1], 0])
            + rng.normal(0, 0.6) * np.array([dt**2 / 2, dt])
        )
        quality = 0 if case == "quality" and 30 <= k < 60 else 1
        y = truth[0] + (0.04 * truth[0] ** 2 if case == "nonlinear" else 0)
        z = float(y + rng.normal(0, 0.4 if quality else 0.8))
        if case == "contamination" and k and k % 10 == 0:
            z += 8
        if case == "missing" and 30 <= k < 50:
            z = None
        frames.append((dt, quality, z, truth.tolist()))
    return frames


def score(frames: list, states: list, covs: list, times: list, rejected: int) -> dict:
    errors = np.asarray(states) - np.array([row[-1] for row in frames])
    # A collapsed particle cloud has no invertible covariance.
    nees = [
        d @ np.linalg.solve(P, d) / 2
        for d, P in zip(errors, covs)
        if np.linalg.eigvalsh(P)[0] > 1e-12
    ]
    return dict(
        bias_m=float(errors[:, 0].mean()),
        rmse_m=float(np.sqrt(np.mean(errors[:, 0] ** 2))),
        nees=float(np.mean(nees)) if nees else None,
        invalid_nees=len(errors) - len(nees),
        rejected=rejected,
        mean_us=float(np.mean(times)),
        p50_us=float(np.percentile(times, 50)),
        p95_us=float(np.percentile(times, 95)),
        fps=1e6 / float(np.mean(times)),
        states=np.asarray(states).tolist(),
        covariances=np.asarray(covs).tolist(),
        times_us=times,
    )


def trial(frames: list, method: str, seed: int, nonlinear: bool) -> dict:
    rng = np.random.default_rng(seed + 2000)
    x = np.array([4.0, 0.0])
    P = np.eye(2)
    points = rng.normal(size=(2048, 2)) + x
    weights = np.full(len(points), 1 / len(points))
    model = e.AdaptiveNoise(method if method in ("Q", "I", "QI") else "F")
    states, covs, transitions, process, times = [], [], [], [], []
    rejected = 0

    def h(v):
        y = v[..., 0:1]
        return y + 0.04 * y**2 if nonlinear else y

    for dt, q, value, _ in frames:
        start = perf_counter_ns()
        z = None if value is None else np.array([value])
        F = np.array([[1.0, dt], [0.0, 1.0]])
        g = np.array([dt**2 / 2, dt]) * 0.6
        Q = np.outer(g, g)
        R = np.array([[0.16 * model.scale(q)]])
        if method == "PF":
            points = points @ F.T + rng.normal(size=(len(points), 1)) * g
            if z is not None:
                likelihood = -0.5 * ((h(points)[:, 0] - z[0]) / 0.4) ** 2
                points, weights, _ = e.particle_update(points, weights, likelihood, rng)
            x = weights @ points
            delta = points - x
            P = (delta.T * weights) @ delta
        else:
            if method == "UKF":
                x, P = e.ukf_predict(x, P, lambda s: F @ s, Q)
                x, P, nis, ok = e.ukf_update(x, P, z, h, R, gate=9)
            else:
                x, P = e.predict(x, P, F, Q)
                if nonlinear:
                    x, P, nis, ok = e.ekf_update(x, P, z, h, R, gate=9)
                else:
                    x, P, nis, ok = e.update(x, P, z, [[1.0, 0.0]], R, gate=9)
            model.observe(nis, 1)
            rejected += int(not ok and z is not None)
        times.append((perf_counter_ns() - start) / 1000)
        states.append(x)
        covs.append(P)
        transitions.append(F)
        process.append(Q)
    result = {method: score(frames, states, covs, times, rejected)}
    if method == "F":
        start = perf_counter_ns()
        x, p = e.smooth(states, covs, transitions[1:], process[1:])
        result["RTS"] = score(
            frames, x, p, [(perf_counter_ns() - start) / 1000 / len(frames)], rejected
        )
    return result


def aggregate(rows: dict) -> dict:
    summary = {}
    for case, runs in rows.items():
        summary[case] = {}
        for method in next(iter(runs.values()))["methods"]:
            values = [r["methods"][method] for r in runs.values()]
            summary[case][method] = {
                name: float(np.mean([v[name] for v in values]))
                for name in ("bias_m", "rmse_m", "rejected", "mean_us", "fps")
            }
            valid = [v["nees"] for v in values if v["nees"] is not None]
            summary[case][method]["nees"] = float(np.mean(valid)) if valid else None
            summary[case][method]["invalid_nees"] = sum(
                v["invalid_nees"] for v in values
            )
            times = np.concatenate([v["times_us"] for v in values])
            summary[case][method].update(
                p50_us=float(np.percentile(times, 50)),
                p95_us=float(np.percentile(times, 95)),
            )
    values = [r["methods"] for r in rows["quality"].values()]
    delta = np.array([v["QI"]["rmse_m"] - v["F"]["rmse_m"] for v in values])
    samples = (
        np.random.default_rng(331).choice(delta, size=(10000, len(delta))).mean(axis=1)
    )
    summary["paired"] = dict(
        differences_m=delta.tolist(),
        mean_m=float(delta.mean()),
        ci95_m=np.percentile(samples, [2.5, 97.5]).tolist(),
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    out = args.output
    if args.replay:
        manifest = json.loads((out / "manifest.json").read_bytes())
        archive = out / "rows.json.gz"
        raw = (
            gzip.decompress(archive.read_bytes())
            if archive.is_file()
            else (out / "rows.json").read_bytes()
        )
        summary = (out / "summary.json").read_bytes()
        for key, content in (("rows", raw), ("summary", summary)):
            if hashlib.sha256(content).hexdigest() != manifest[key]:
                raise ValueError(f"Digest mismatch: {key}")
        rows = json.loads(raw)
        for runs in rows.values():
            for run in runs.values():
                for values in run["methods"].values():
                    delta = np.array(values["states"])[:, 0] - np.array(
                        [f[-1][0] for f in run["frames"]]
                    )
                    np.testing.assert_allclose(
                        np.sqrt(delta @ delta / len(delta)),
                        values["rmse_m"],
                        rtol=1e-10,
                    )
        if aggregate(rows) != json.loads(summary):
            raise ValueError("Aggregates do not match")
        print("All aggregates match")
        return
    out.mkdir(parents=True, exist_ok=False)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    manifest = dict(
        start=datetime.now(timezone.utc).isoformat(),
        commit=git("rev-parse", "HEAD"),
        diff=git("status", "--short"),
        system=platform.platform(),
        processor=platform.processor(),
        python=sys.version,
        numpy=np.__version__,
        threads=1,
        protocol=hashlib.sha256(Path("docs/protocol.md").read_bytes()).hexdigest(),
    )
    rows = {}
    for case in ("clean", "jitter", "nonlinear", "quality", "contamination", "missing"):
        rows[case] = {}
        for seed in range(39, 48):
            frames = generate(case, seed)
            methods = {}
            for method in ("F", "Q", "I", "QI", "UKF", "PF"):
                methods.update(trial(frames, method, seed, case == "nonlinear"))
            if seed != 39:
                rows[case][seed] = dict(frames=frames, methods=methods)
            elif case == "clean":
                manifest["first_step_us"] = {
                    m: v["times_us"][0] for m, v in methods.items()
                }
    for name, content in (("rows", rows), ("summary", aggregate(rows))):
        path = out / (name + ".json")
        path.write_text(
            json.dumps(
                content, allow_nan=False, indent=2 if name == "summary" else None
            )
        )
        manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["end"] = datetime.now(timezone.utc).isoformat()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(aggregate(rows)["paired"])


if __name__ == "__main__":
    main()
