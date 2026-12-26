from numpy.testing import assert_allclose
from experiments.factorial import jobs, fingerprint, compute
from experiments.planar import scenario, wrap
from robotics_estimation.planar import observe


def test_change_noise_only():
    a = scenario(51, "diff", False)
    b = scenario(51, "diff", False, noise_scale=2)
    c = scenario(51, "diff", False, repeated=True)
    assert fingerprint(a) != fingerprint(b)
    assert_allclose(a[3], b[3])
    assert_allclose(a[3], c[3])
    for i, f in enumerate(a[2]):
        if f.z is not None:
            expected = observe(a[3][i], f.landmark)
            assert_allclose(
                wrap(b[2][i].z - expected), 2 * wrap(f.z - expected), atol=1e-12
            )


def test_randomized_method_order_keeps_input_keys():
    tasks = list(jobs(61))
    assert len(tasks) == 160
    group = [compute(job, 5) for job in tasks[:5]]
    assert len({r["source"] for r in group}) == 1
    calls = {
        job["method"]: result["summary"]["calls"] for job, result in zip(tasks, group)
    }
    assert calls["ekf"] == 5 and calls["fixed2"] == 10 and calls["fixed4"] == 20
    assert calls["scaled"] <= 20 and calls["search"] <= 20
