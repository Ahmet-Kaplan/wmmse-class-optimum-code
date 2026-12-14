import numpy as np, os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here); sys.path.insert(0, os.path.dirname(here))
from best_linear import best_linear_rate_k3
from sinr_sdp import min_power_for_targets
from baselines import wmmse_solver
from data_generator import generate_channel_dataset, compute_sum_rate


def test_sdr_is_still_tight_at_k3():
    from sinr_sdp import min_power_for_targets as mp
    rng = np.random.default_rng(11)
    for _ in range(4):
        h = (rng.normal(size=(3, 8)) + 1j * rng.normal(size=(3, 8))) / np.sqrt(2)
        out = mp(h, np.full(3, 1.5), 0.1)
        assert all(r == 1 for r in out["ranks"]), out["ranks"]


def test_k3_optimum_is_never_below_wmmse():
    H, _ = generate_channel_dataset(2, M=8, K=3, seed=202)
    W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
    for i in range(2):
        out = best_linear_rate_k3(H[i].numpy(), W[i].numpy(), 1.0, 0.1, grid=4)
        heb = float(compute_sum_rate(W[i:i + 1], H[i:i + 1], 0.1))
        assert out["rate"] >= heb - 1e-4, (out["rate"], heb)


def test_k3_targets_are_feasible():
    H, _ = generate_channel_dataset(1, M=6, K=3, seed=203)
    out = best_linear_rate_k3(H[0].numpy(), None, 1.0, 0.1, grid=3)
    p = min_power_for_targets(H[0].numpy(), np.array(out["targets"]), 0.1)["power"]
    assert p <= 1.0 + 1e-3, (p, out["targets"])
