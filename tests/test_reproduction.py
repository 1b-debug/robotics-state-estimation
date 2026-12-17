import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from compare import compare


@pytest.mark.parametrize("variance", ["-1", "0", "nan", "inf"])
def test_invalid_variance(variance):
    process = subprocess.run(
        [sys.executable, "-m", "robotics_estimation", "--variance", variance],
        text=True,
        capture_output=True,
    )
    assert process.returncode == 2
    assert "finite and positive" in process.stderr


def test_reproduction_detects_regression():
    reference = json.loads(Path("results/summary.json").read_bytes())
    actual = copy.deepcopy(reference)
    actual["quality"]["QI"]["mean_us"] += 100
    assert compare(reference, actual) == 0
    actual["quality"]["QI"]["rmse_m"] += 0.01
    with pytest.raises(AssertionError):
        compare(reference, actual)
