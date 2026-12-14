"""SNR robustness of the exact-optimum parity.

The reference table is at sigma^2 = 0.1. A natural first generalisation
question is whether the parts-per-million parity is an artefact of one noise
level. This recomputes the exact optimum and the WMMSE rate at two further
noise levels, one 10 dB easier and one 10 dB harder, in the three cheap cells.
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, "..")
from best_linear import (best_linear_rate_k2_refined, best_linear_rate_k3,
                         best_linear_rate_exhaustive)
from baselines import wmmse_solver
from data_generator import generate_channel_dataset, compute_sum_rate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "results_snr_robustness.json")

CONFIG = [
    # (M, K, seeds, channels, grid, k2?)
    (4, 2, [42, 123], 3, 8, True),
    (4, 3, [42, 123], 3, 6, False),
    (4, 4, [42, 123], 3, 5, False),
]
SIGMAS = [0.01, 1.0]          # 0.1 is the reference table and already done


def main() -> None:
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for M, K, seeds, n_ch, grid, k2 in CONFIG:
        for seed in seeds:
            H, _ = generate_channel_dataset(n_ch, M=M, K=K, seed=seed)
            for sigma in SIGMAS:
                W = wmmse_solver(H, p_max=1.0, noise_var=sigma, num_iters=200)
                for i in range(n_ch):
                    k = f"M{M}_K{K}_s{seed}_c{i}_s{sigma}"
                    if k in done:
                        continue
                    t0 = time.time()
                    if k2:
                        r = best_linear_rate_k2_refined(H[i].numpy(), W[i].numpy(),
                                                        1.0, sigma, grid=grid)
                    elif K == 3:
                        r = best_linear_rate_k3(H[i].numpy(), W[i].numpy(), 1.0, sigma,
                                                grid=grid, bisect_iters=14,
                                                refine_iters=8)
                    else:
                        r = best_linear_rate_exhaustive(H[i].numpy(), W[i].numpy(),
                                                        1.0, sigma, grid=grid,
                                                        bisect_iters=14,
                                                        refine_iters=8)
                    heb = float(compute_sum_rate(W[i:i + 1], H[i:i + 1], sigma))
                    done[k] = {"M": M, "K": K, "seed": seed, "channel": i,
                               "sigma": sigma, "exact": r["rate"], "wmmse": heb,
                               "gap": r["rate"] - heb, "source": r["source"],
                               "seconds": time.time() - t0}
                    json.dump(done, open(OUT, "w"), indent=2)
                    d = done[k]
                    print(f"{k:26s} exact {d['exact']:9.5f} wmmse {d['wmmse']:9.5f} "
                          f"gap {d['gap']:+.2e} [{d['source']}] {d['seconds']:.0f}s",
                          flush=True)
    print("done:", len(done))


if __name__ == "__main__":
    main()
