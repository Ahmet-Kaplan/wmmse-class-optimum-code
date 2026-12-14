"""Does the exact linear optimum ever exceed WMMSE? A wider sweep.

Sized by measured cost: 73 s per channel at M=8,K=2 and 633 s at M=16,K=2, so the
sixteen-antenna case gets few channels and the small cases get many. Resumable and
saved after every channel, because this is an hour of SCIP-quality SDP time.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "..")
from best_linear import best_linear_rate_k2_refined, best_linear_rate_k3
from baselines import wmmse_solver
from data_generator import generate_channel_dataset, compute_sum_rate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_sweep.json")

CONFIG = [
    # (M, K, seeds, channels, grid)
    (4, 2, [42, 123, 456], 6, 10),
    (8, 2, [42, 123, 456], 6, 8),
    (16, 2, [42], 4, 5),
    (4, 3, [42, 123, 456], 4, 4),
    (8, 3, [42, 123], 3, 4),
]


def key(M, K, seed, ch):
    return f"M{M}_K{K}_s{seed}_c{ch}"


def main() -> None:
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for M, K, seeds, n_ch, grid in CONFIG:
        for seed in seeds:
            H, _ = generate_channel_dataset(n_ch, M=M, K=K, seed=seed)
            W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
            for i in range(n_ch):
                k = key(M, K, seed, i)
                if k in done:
                    continue
                t0 = time.time()
                if K == 2:
                    r = best_linear_rate_k2_refined(H[i].numpy(), W[i].numpy(),
                                                    1.0, 0.1, grid=grid)
                else:
                    r = best_linear_rate_k3(H[i].numpy(), W[i].numpy(), 1.0, 0.1,
                                            grid=grid, bisect_iters=14,
                                            refine_iters=8)
                heb = float(compute_sum_rate(W[i:i + 1], H[i:i + 1], 0.1))
                done[k] = {"M": M, "K": K, "seed": seed, "channel": i,
                           "exact": r["rate"], "wmmse": heb,
                           "gap": r["rate"] - heb, "source": r["source"],
                           "seconds": time.time() - t0}
                json.dump(done, open(OUT, "w"), indent=2)
                print(f"{k:22s} exact {r['rate']:9.5f} wmmse {heb:9.5f} "
                      f"gap {r['rate']-heb:+.2e} [{r['source']}] "
                      f"{time.time()-t0:5.0f}s", flush=True)
    gaps = [v["gap"] for v in done.values()]
    print(f"\n{len(gaps)} instances, largest gap {max(gaps):+.2e} bits/s/Hz")


if __name__ == "__main__":
    main()
