import numpy as np
from numpy.testing import assert_allclose
import pytest
from experiments.planar import Tracker, scenario, Q, R
from robotics_estimation import planar as p


@pytest.mark.parametrize(
    "base,endpoint,n", [("ekf", "endpoint1", 1), ("fixed3", "endpoint3", 3)]
)
def test_relinearization_keeps_mean(base, endpoint, n):
    x, P, frames, _ = scenario(61, "diff", True, noise_scale=2)
    f = frames[0]
    y, _, _ = Tracker(base, x, P, 61).step(f)
    a, C, stats = Tracker(endpoint, x, P, 61).step(f)
    assert_allclose(a, y, atol=1e-14)
    F = p.transition_jacobian(x, f.v, f.w, 0.1)
    H = p.observation_jacobian(a, f.landmark)
    reference = np.linalg.inv(
        np.linalg.inv(F @ P @ F.T + Q) + H.T @ np.linalg.solve(4 * R, H)
    )
    assert_allclose(C, reference, atol=1e-12)
    assert stats["calls"] == n and stats["jacobians"] == n + 1
    _, _, missing = Tracker(endpoint, x, P, 61).step(frames[31])
    assert missing["calls"] == missing["jacobians"] == 0
