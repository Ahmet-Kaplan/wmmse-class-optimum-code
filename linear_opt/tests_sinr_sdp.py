import numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sinr_sdp import min_power_for_targets, achieved_sinr


def test_targets_are_met_by_the_returned_covariances():
    rng = np.random.default_rng(0)
    h = (rng.normal(size=(3, 6)) + 1j * rng.normal(size=(3, 6))) / np.sqrt(2)
    targets = np.array([1.0, 1.0, 1.0])
    out = min_power_for_targets(h, targets, noise_var=0.1)
    assert out["status"] in ("optimal", "optimal_inaccurate")
    sinr = achieved_sinr(h, out["Q"], noise_var=0.1)
    assert np.all(sinr >= targets - 1e-4), (sinr, targets)


def test_power_grows_with_the_targets():
    rng = np.random.default_rng(1)
    h = (rng.normal(size=(2, 8)) + 1j * rng.normal(size=(2, 8))) / np.sqrt(2)
    lo = min_power_for_targets(h, np.array([1.0, 1.0]), 0.1)["power"]
    hi = min_power_for_targets(h, np.array([10.0, 10.0]), 0.1)["power"]
    assert hi > lo


def test_single_user_min_power_is_the_closed_form():
    """One user: min power = gamma * sigma^2 / ||h||^2."""
    rng = np.random.default_rng(2)
    h = (rng.normal(size=(1, 5)) + 1j * rng.normal(size=(1, 5))) / np.sqrt(2)
    g, s2 = 3.0, 0.1
    out = min_power_for_targets(h, np.array([g]), noise_var=s2)
    expected = g * s2 / float(np.sum(np.abs(h[0]) ** 2))
    assert abs(out["power"] - expected) / expected < 1e-4, (out["power"], expected)


def test_relaxation_is_tight_rank_one():
    """The whole approach rests on this: if the SDR were loose, the value would
    not be the true minimum power and every rate built on it would be wrong."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        h = (rng.normal(size=(3, 8)) + 1j * rng.normal(size=(3, 8))) / np.sqrt(2)
        out = min_power_for_targets(h, np.full(3, 2.0), 0.1)
        assert all(r == 1 for r in out["ranks"]), out["ranks"]
