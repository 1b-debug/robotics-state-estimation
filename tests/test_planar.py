import numpy as np
from numpy.testing import assert_allclose
import pytest
from robotics_estimation import planar as p, jacobian


def test_arc_same_radius_two_drives():
    for v, w in [p.differential(0.75, 1.25, 0.5), p.bicycle(1, np.arctan(2), 2)]:
        assert_allclose(
            p.propagate([0, 0, 0], v, w, np.pi / 2), [1, 1, np.pi / 2], atol=1e-13
        )
        assert_allclose(p.propagate([0, 0, 0], v, w, 2 * np.pi), [0, 0, 0], atol=1e-13)


def test_pivot_reverse_and_small_rate():
    assert_allclose(p.propagate([2, 3, 0], *p.differential(-1, 1, 1), 0.5), [2, 3, 1])
    assert_allclose(p.propagate([0, 0, 0], -2, 1e-15, 0.25), [-0.5, 0, 0], atol=1e-14)
    pose = np.array([1.0, 2.0, np.pi - 0.01])
    a = p.propagate(pose, 1, 0.2, 0.2)
    assert a[2] < 0
    assert_allclose(p.propagate(a, -1, -0.2, 0.2), pose, atol=1e-13)


def test_jacobians_and_bearing():
    pose = np.array([0.2, -0.4, 0.3])
    ref = [3, 4]
    assert_allclose(
        p.transition_jacobian(pose, 2.0, -0.7, 0.1),
        jacobian(lambda x: p.propagate(x, 2.0, -0.7, 0.1), pose),
        atol=1e-9,
    )
    assert_allclose(
        p.observation_jacobian(pose, ref),
        jacobian(lambda x: p.observe(x, ref), pose),
        atol=1e-9,
    )
    assert_allclose(p.observe([0, 0, -np.pi + 0.01], [-2, 0]), [2, -0.01])


@pytest.mark.parametrize(
    "func,args",
    [
        (p.bicycle, (1, np.pi / 2, 1)),
        (p.differential, (0, 1, 0)),
        (p.observe, ([0, 0, 0], [0, 0])),
        (p.propagate, ([1, 1, 1], 1, 1, 0)),
    ],
)
def test_invalid_geometry(func, args):
    with pytest.raises(ValueError):
        func(*args)
