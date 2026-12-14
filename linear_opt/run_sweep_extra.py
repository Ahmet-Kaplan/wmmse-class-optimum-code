"""Extra seeds for the cheap cells, to tighten the per-instance statistics.

The table's cells (4,2), (4,3) and (4,4) are cheap (3-35 s per instance), so
their sample sizes can grow at negligible cost. New seeds only: the keys carry
the seed, so nothing the main sweeps produced is touched, and the aggregation
step picks the
extra file up at the lowest priority.
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, "..")
from best_linear import (best_linear_rate_k2_refined, best_linear_rate_k3,
                         best_linear_rate_exhaustive)
from baselines import wmmse_solver
from data_generator import generate_channel_dataset, compute_sum_rate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "results_extra.json")

CONFIG = [
    # (M, K, seeds, channels, grid, k2?)
    (4, 2, [789, 1111], 6, 8, True),
    (4, 3, [789, 1111], 4, 6, False),
    (4, 4, [789, 1111], 5, 5, False),
]


def main() -> None:
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for M, K, seeds, n_ch, grid, k2 in CONFIG:
        for seed in seeds:
            H, _ = generate_channel_dataset(n_ch, M=M, K=K, seed=seed)
            W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
            for i in range(n_ch):
                k = f"M{M}_K{K}_s{seed}_c{i}"
                if k in done:
                    continue
                t0 = time.time()
                if k2:
                    r = best_linear_rate_k2_refined(H[i].numpy(), W[i].numpy(),
                                                    1.0, 0.1, grid=grid)
                elif K == 3:
                    r = best_linear_rate_k3(H[i].numpy(), W[i].numpy(), 1.0, 0.1,
                                            grid=grid, bisect_iters=14,
                                            refine_iters=8)
                else:
                    r = best_linear_rate_exhaustive(H[i].numpy(), W[i].numpy(),
                                                    1.0, 0.1, grid=grid,
                                                    bisect_iters=14,
                                                    refine_iters=8)
                heb = float(compute_sum_rate(W[i:i + 1], H[i:i + 1], 0.1))
                done[k] = {"M": M, "K": K, "seed": seed, "channel": i,
                           "exact": r["rate"], "wmmse": heb,
                           "gap": r["rate"] - heb, "source": r["source"],
                           "seconds": time.time() - t0}
                json.dump(done, open(OUT, "w"), indent=2)
                d = done[k]
                print(f"{k:20s} exact {d['exact']:9.5f} wmmse {d['wmmse']:9.5f} "
                      f"gap {d['gap']:+.2e} [{d['source']}] {d['seconds']:.0f}s",
                      flush=True)
    print("done:", len(done))


if __name__ == "__main__":
    main()
