"""Census v2: estimate the exact optimum with the strengthened protocol.

v1 had two defects, both found by cross-checking a single instance by hand:
the boundary scan was seeded with the zero-forcing beamformer instead of the
WMMSE solution (so its 'at least the seed' guarantee was lost), and 30 restarts
missed a narrow two-user basin that a different random stream found. The
estimator here is the max over every lower bound we can produce per instance:

  R* = max( scan(seed) for seed in {WMMSE-ZF endpoint, best restart endpoint},
            best restart endpoint )

every term is a feasible point or a seeded scan, so the max is still a lower
bound on the true class optimum, and the headroom above WMMSE-ZF is real by
construction. Cells (4,4) fully loaded, sigma^2 in {0.1, 0.01}, sixteen
instances per level.
"""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, "..")
from baselines import wmmse_step, zero_forcing_beamforming
from best_linear import best_linear_rate_exhaustive, achieved_sinrs
from data_generator import generate_channel_dataset, compute_sum_rate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "results_low_noise_census_v2.json")
SIGMAS = [0.1, 0.01]
SEEDS = [42, 123, 789, 1111]
N_CH = 4
N_RESTARTS = 40
RESTART_ITERS = 500


def run_wmmse(H_one, W0, sigma, iters):
    W = W0
    for _ in range(iters):
        W = wmmse_step(W, H_one, noise_var=sigma, p_max=1.0)
    return W


def main() -> None:
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for sigma in SIGMAS:
        for seed in SEEDS:
            key0 = f"sigma{sigma}_s{seed}"
            if key0 in done:
                continue
            H, _ = generate_channel_dataset(N_CH, M=4, K=4, seed=seed)
            W_zf_init = zero_forcing_beamforming(H, p_max=1.0)
            rec = {}
            for i in range(N_CH):
                t0 = time.time()
                H_one = H[i:i + 1]
                # term 1: WMMSE from the standard warm start, solved deep
                W_zf = run_wmmse(H_one, W_zf_init[i:i + 1], sigma, 2000)
                r_zf = float(compute_sum_rate(Wz := W_zf, H_one, sigma))
                g_zf = achieved_sinrs(H[i].numpy(), Wz[0].numpy(), sigma)
                # term 2: best of many random restarts
                r_ms, g_ms, W_ms = r_zf, g_zf, Wz
                gen = torch.Generator().manual_seed(7919 * seed + i)
                for r_i in range(N_RESTARTS):
                    W0 = torch.randn(1, 4, 4, dtype=H_one.dtype,
                                     generator=gen) / np.sqrt(4)
                    Wr = run_wmmse(H_one, W0, sigma, RESTART_ITERS)
                    r_r = float(compute_sum_rate(Wr, H_one, sigma))
                    if r_r > r_ms:
                        r_ms, g_ms, W_ms = r_r, achieved_sinrs(
                            H[i].numpy(), Wr[0].numpy(), sigma), Wr
                # terms 3-4: boundary scans seeded at the two best points
                scans = {}
                for name, W_seed in (("zf", Wz), ("restart", W_ms)):
                    ex = best_linear_rate_exhaustive(
                        H[i].numpy(), W_seed[0].numpy(), 1.0, sigma,
                        grid=5, bisect_iters=16, refine_iters=12)
                    scans[name] = ex["rate"]
                r_opt = max(r_zf, r_ms, *scans.values())
                best_name = {r_zf: "zf", r_ms: "restart",
                             scans["zf"]: "scan(zf)",
                             scans["restart"]: "scan(restart)"}[r_opt]
                rec[f"ch{i}"] = {
                    "wmmse_zf": r_zf, "wmmse_best_restart": r_ms,
                    "scan_zf": scans["zf"], "scan_restart": scans["restart"],
                    "opt_lower_bound": r_opt, "attained_by": best_name,
                    "headroom_zf": r_opt - r_zf,
                    "restart_beats_scan": bool(r_ms > max(scans.values())),
                }
                c = rec[f"ch{i}"]
                print(f"sigma{sigma} s{seed} ch{i}: zf {r_zf:.5f} "
                      f"restart {r_ms:.5f} scan(zf) {scans['zf']:.5f} "
                      f"scan(rs) {scans['restart']:.5f} opt {r_opt:.5f} "
                      f"[{best_name}] {time.time()-t0:.0f}s", flush=True)
            done[key0] = rec
            json.dump(done, open(OUT, "w"), indent=2)
    print("done")


if __name__ == "__main__":
    main()
