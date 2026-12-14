"""Extend the exact-optimum study to K=4 and to more M=16 instances.

The K=2 and K=3 results used exhaustive boundary scans. Beyond that the scan grows
as K-1 dimensions, so this uses the coordinate walk in best_linear_rate_general --
which the K=2 and K=3 tests show agrees with the exhaustive scans -- and says so.
M=16 costs about 10 minutes per channel, so it gets few channels and two seeds.
"""
import json, os, sys, time
sys.path.insert(0, "..")
from best_linear import best_linear_rate_general
from baselines import wmmse_solver
from data_generator import generate_channel_dataset, compute_sum_rate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_sweep2.json")
# Cheap cells first so the reference table fills in; M=16 costs ~10 min per channel.
CONFIG = [
    (4, 4, [42, 123], 5),       # the new user count, cheap
    (8, 4, [42, 123], 5),
    (16, 2, [42, 123], 4),      # ~10 min per channel
]


def main() -> None:
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for M, K, seeds, n_ch in CONFIG:
        for seed in seeds:
            H, _ = generate_channel_dataset(n_ch, M=M, K=K, seed=seed)
            W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
            for i in range(n_ch):
                k = f"M{M}_K{K}_s{seed}_c{i}"
                if k in done:
                    continue
                t0 = time.time()
                r = best_linear_rate_general(H[i].numpy(), W[i].numpy(), 1.0, 0.1,
                                             starts=6, iters=8, bisect_iters=14,
                                             seed=seed + i)
                heb = float(compute_sum_rate(W[i:i + 1], H[i:i + 1], 0.1))
                done[k] = {"M": M, "K": K, "seed": seed, "channel": i,
                           "exact": r["rate"], "wmmse": heb,
                           "gap": r["rate"] - heb, "source": r["source"],
                           "method": "coordinate-walk",
                           "seconds": time.time() - t0}
                json.dump(done, open(OUT, "w"), indent=2)
                print(f"{k:20s} exact {r['rate']:9.5f} wmmse {heb:9.5f} "
                      f"gap {r['rate']-heb:+.2e} [{r['source']}] "
                      f"{time.time()-t0:5.0f}s", flush=True)
    gaps = [v["gap"] for v in done.values()]
    print(f"\n{len(gaps)} instances, largest gap {max(gaps):+.2e} bits/s/Hz")


if __name__ == "__main__":
    main()
