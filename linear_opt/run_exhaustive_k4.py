"""K=4 by dense boundary scan, plus a resolution study.

The coordinate walk was the weakest part of the search: it follows one path along
the boundary and can in principle stall. This replaces it with a full 3-D grid in
(gamma_1, gamma_2, gamma_3) and bisection on gamma_4, then local refinement.

A scan is still not a proof, so the honest standard is convergence: the same
instances are recomputed at grids 3, 4, 5 and 6, and the answer must stop moving.
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, "..")
from best_linear import best_linear_rate_exhaustive
from baselines import wmmse_solver
from data_generator import generate_channel_dataset, compute_sum_rate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_exhaustive.json")


def main() -> None:
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    # resolution study on two channels
    for (M, K, seed) in [(8, 4, 42)]:
        H, _ = generate_channel_dataset(2, M=M, K=K, seed=seed)
        W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
        for i in range(2):
            for grid in (3, 4, 5, 6):
                key = f"res_M{M}_K{K}_s{seed}_c{i}_g{grid}"
                if key in done:
                    continue
                t0 = time.time()
                r = best_linear_rate_exhaustive(H[i].numpy(), W[i].numpy(), 1.0,
                                                0.1, grid=grid)
                done[key] = {"kind": "resolution", "M": M, "K": K, "channel": i,
                             "grid": grid, "rate": r["rate"],
                             "seconds": time.time() - t0}
                json.dump(done, open(OUT, "w"), indent=2)
                print(f"{key:34s} rate {r['rate']:.6f} [{r['source']}] "
                      f"{time.time()-t0:5.0f}s", flush=True)

    # the K=4 cells themselves
    for (M, K, seeds, n_ch) in [(4, 4, [42, 123], 5), (8, 4, [42, 123], 5)]:
        for seed in seeds:
            H, _ = generate_channel_dataset(n_ch, M=M, K=K, seed=seed)
            W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
            for i in range(n_ch):
                key = f"M{M}_K{K}_s{seed}_c{i}"
                if key in done:
                    continue
                t0 = time.time()
                r = best_linear_rate_exhaustive(H[i].numpy(), W[i].numpy(), 1.0,
                                                0.1, grid=5)
                heb = float(compute_sum_rate(W[i:i + 1], H[i:i + 1], 0.1))
                done[key] = {"kind": "cell", "M": M, "K": K, "seed": seed,
                             "channel": i, "grid": 5, "exact": r["rate"],
                             "wmmse": heb, "gap": r["rate"] - heb,
                             "source": r["source"], "method": "dense-scan",
                             "seconds": time.time() - t0}
                json.dump(done, open(OUT, "w"), indent=2)
                print(f"{key:22s} exact {r['rate']:9.5f} wmmse {heb:9.5f} "
                      f"gap {r['rate']-heb:+.2e} [{r['source']}] "
                      f"{time.time()-t0:5.0f}s", flush=True)

    res = [v for v in done.values() if v["kind"] == "resolution"]
    cells = [v for v in done.values() if v["kind"] == "cell"]
    if cells:
        print(f"\n{len(cells)} K=4 cells, largest gap "
              f"{max(v['gap'] for v in cells):+.2e}")
    if res:
        print(f"resolution study: {len(res)} runs")


if __name__ == "__main__":
    main()
