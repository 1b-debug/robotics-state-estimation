"""Compare independently generated synthetic trials to the published table."""

import argparse
import json
from pathlib import Path
import numpy as np


def compare(reference: dict, actual: dict) -> float:
    if set(actual) != set(reference) or len(reference) != 7:
        raise ValueError("Expected six scenarios and the paired comparison")
    maximum = 0.0
    for scenario, methods in reference.items():
        if scenario == "paired":
            if set(methods) != set(actual[scenario]):
                raise ValueError("Paired statistic missing")
            for key, expected in methods.items():
                np.testing.assert_allclose(
                    actual[scenario][key], expected, rtol=1e-10, atol=1e-10
                )
            continue
        if set(actual[scenario]) != set(methods) or len(methods) != 7:
            raise ValueError(f"Methods differ in {scenario}")
        for name, row in methods.items():
            new = actual[scenario][name]
            for field in ("rmse_m", "bias_m", "nees", "invalid_nees", "rejected"):
                np.testing.assert_allclose(
                    new[field],
                    row[field],
                    atol=1e-10,
                    rtol=1e-10,
                    err_msg=f"{scenario}/{name}/{field}",
                )
            maximum = max(maximum, abs(new["rmse_m"] - row["rmse_m"]))
    return maximum


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    path = parser.parse_args().run
    diff = compare(
        json.loads(Path("results/summary.json").read_bytes()),
        json.loads((path / "summary.json").read_bytes()),
    )
    print(f"42 rows and paired statistics match. Largest RMSE difference {diff:.3g} m.")
