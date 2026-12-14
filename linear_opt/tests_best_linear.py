import numpy as np, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from best_linear import best_linear_rate_k2
from sinr_sdp import min_power_for_targets
from baselines import wmmse_solver
from data_generator import generate_channel_dataset, compute_sum_rate


def test_exact_optimum_is_never_below_a_heuristic():
    """WMMSE is a heuristic, so it cannot exceed the verified optimum by more
    than the grid resolution of this search."""
    H, _ = generate_channel_dataset(3, M=8, K=2, seed=101)
    W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=100)
    for i in range(3):
        exact = best_linear_rate_k2(H[i].numpy(), 1.0, 0.1)["rate"]
        heuristic = float(compute_sum_rate(W[i:i + 1], H[i:i + 1], 0.1))
        assert exact >= heuristic - 0.05, (exact, heuristic)


def test_the_reported_targets_are_feasible():
    H, _ = generate_channel_dataset(2, M=6, K=2, seed=102)
    for i in range(2):
        out = best_linear_rate_k2(H[i].numpy(), 1.0, 0.1)
        p = min_power_for_targets(H[i].numpy(), np.array(out["targets"]), 0.1)["power"]
        assert p <= 1.0 + 1e-3, (p, out["targets"])


def test_refined_search_never_falls_below_wmmse():
    """A verified optimum cannot be worse than an achievable point."""
    from best_linear import best_linear_rate_k2_refined
    H, _ = generate_channel_dataset(3, M=8, K=2, seed=101)
    W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
    for i in range(3):
        out = best_linear_rate_k2_refined(H[i].numpy(), W[i].numpy(), 1.0, 0.1)
        heb = float(compute_sum_rate(W[i:i + 1], H[i:i + 1], 0.1))
        # compute_sum_rate runs in complex64, so agreement is limited to ~1e-6;
        # a real gap in this problem would be orders of magnitude larger.
        assert out["rate"] >= heb - 1e-4, (out["rate"], heb)
