import numpy as np
from numpy.testing import assert_allclose
import pytest
from experiments.roboloc import Dataset, interpolate
from experiments.ranging import functions, propagate, track
from robotics_estimation import jacobian


def test_interpolate_without_extrapolation():
    valid, xyz = interpolate(
        [1.0, 3.0], [[0.0, 1.0, 2.0], [4.0, 3.0, 0.0]], [0.5, 1.0, 2.0, 3.0, 4.0]
    )
    assert valid.tolist() == [False, True, True, True, False]
    assert_allclose(xyz[2], [2.0, 2.0, 1.0])
    assert np.isnan(xyz[~valid]).all()
    with pytest.raises(ValueError):
        interpolate([2.0, 2.0], np.zeros((2, 3)), [2.0])


def test_ranges_and_noise_composition():
    x = np.arange(6, dtype=float)
    h, dh = functions(np.array([1.0, 4.0, -2.0]))
    assert_allclose(dh(x), jacobian(h, x), atol=1e-9)
    y, C = propagate(x, np.eye(6), 0.3)
    a, B = propagate(y, C, 0.1)
    b, D = propagate(x, np.eye(6), 0.4)
    assert_allclose(a, b)
    assert_allclose(B, D)
    with pytest.raises(ValueError):
        propagate(x, np.eye(6), -0.1)


def test_no_reference_input_shared_time_and_guard():
    raw = (
        np.array([0.0, 0.0, 0.1]),
        np.array([0x685A, 0x6867, 0x685B]),
        np.array([2.9, 4.0, 3.0]),
    )
    assert len(list(track("search", raw))) == 3
    with pytest.raises(ValueError, match="开发序列"):
        Dataset.__new__(Dataset).load("reserved")
