import numpy as np, os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here); sys.path.insert(0, os.path.dirname(here))
from best_linear import (best_linear_rate_general, best_linear_rate_k2_refined)
from baselines import wmmse_solver
from data_generator import generate_channel_dataset, compute_sum_rate


def test_general_search_never_falls_below_wmmse():
    for K in (2, 3):
        H, _ = generate_channel_dataset(2, M=8, K=K, seed=404)
        W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
        for i in range(2):
            out = best_linear_rate_general(H[i].numpy(), W[i].numpy(), 1.0, 0.1,
                                           starts=3, iters=5)
            heb = float(compute_sum_rate(W[i:i + 1], H[i:i + 1], 0.1))
            assert out["rate"] >= heb - 1e-4, (K, out["rate"], heb)


def test_general_search_agrees_with_the_exhaustive_k2_scan():
    """The cheap search must not disagree with the exhaustive scan it replaces."""
    H, _ = generate_channel_dataset(2, M=8, K=2, seed=404)
    W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
    for i in range(2):
        fast = best_linear_rate_general(H[i].numpy(), W[i].numpy(), 1.0, 0.1,
                                        starts=4, iters=6)
        slow = best_linear_rate_k2_refined(H[i].numpy(), W[i].numpy(), 1.0, 0.1,
                                          grid=8)
        assert abs(fast["rate"] - slow["rate"]) < 1e-3, (fast, slow)


def test_general_search_handles_four_users():
    H, _ = generate_channel_dataset(1, M=8, K=4, seed=404)
    W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
    out = best_linear_rate_general(H[0].numpy(), W[0].numpy(), 1.0, 0.1,
                                   starts=3, iters=5)
    heb = float(compute_sum_rate(W[0:1], H[0:1], 0.1))
    assert out["rate"] >= heb - 1e-4, (out["rate"], heb)
    assert len(out["targets"]) == 4
