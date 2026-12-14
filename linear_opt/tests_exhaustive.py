import numpy as np, os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here); sys.path.insert(0, os.path.dirname(here))
from best_linear import best_linear_rate_exhaustive, best_linear_rate_general
from baselines import wmmse_solver
from data_generator import generate_channel_dataset, compute_sum_rate


def test_exhaustive_never_falls_below_wmmse_at_k4():
    H, _ = generate_channel_dataset(1, M=8, K=4, seed=701)
    W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
    out = best_linear_rate_exhaustive(H[0].numpy(), W[0].numpy(), 1.0, 0.1, grid=3)
    heb = float(compute_sum_rate(W[0:1], H[0:1], 0.1))
    assert out["rate"] >= heb - 1e-4, (out["rate"], heb)


def test_exhaustive_agrees_with_the_k2_refined_scan():
    from best_linear import best_linear_rate_k2_refined
    H, _ = generate_channel_dataset(1, M=8, K=2, seed=702)
    W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
    a = best_linear_rate_exhaustive(H[0].numpy(), W[0].numpy(), 1.0, 0.1, grid=5)
    b = best_linear_rate_k2_refined(H[0].numpy(), W[0].numpy(), 1.0, 0.1, grid=5)
    assert abs(a["rate"] - b["rate"]) < 1e-3, (a, b)


def test_exhaustive_beats_or_matches_the_coordinate_walk():
    """The dense scan explores points the walk never visits, so it cannot do worse
    by more than numerical noise."""
    H, _ = generate_channel_dataset(1, M=8, K=3, seed=703)
    W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
    walk = best_linear_rate_general(H[0].numpy(), W[0].numpy(), 1.0, 0.1,
                                    starts=3, iters=5)
    scan = best_linear_rate_exhaustive(H[0].numpy(), W[0].numpy(), 1.0, 0.1, grid=4)
    assert scan["rate"] >= walk["rate"] - 1e-3, (scan["rate"], walk["rate"])
