"""How common is the high-SNR headroom above WMMSE's stationary point?

The SNR-robustness sweep found the exact optimum of the linear class up to
0.70 bits/s/Hz above WMMSE at sigma^2 = 0.01 in the fully loaded (4,4) cell,
and the optimal SINR vector it found serves only three of the four users.
WMMSE, initialised at zero forcing, converges to an all-active stationary
point. This census sizes the phenomenon: every (4,4) instance at sigma^2=0.01
and 0.1 is scanned exactly, scored against WMMSE from its standard warm start
and against the best of many random restarts, so the headroom can be split
into 'warm-start artefact' and 'stationary-point structure'.
"""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, "..")
from baselines import wmmse_step, zero_forcing_beamforming
from best_linear import best_linear_rate_exhaustive, achieved_sinrs
from data_generator import generate_channel_dataset, compute_sum_rate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "results_low_noise_census.json")
SIGMAS = [0.1, 0.01]
SEEDS = [42, 123, 789, 1111]
N_CH = 4
N_RESTARTS = 30
RESTART_ITERS = 500


def wmmse_from_init(H, W0, sigma, iters):
    W = W0
    for _ in range(iters):
        W = wmmse_step(W, H, noise_var=sigma, p_max=1.0)
    return W


def main() -> None:
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for sigma in SIGMAS:
        for seed in SEEDS:
            H, _ = generate_channel_dataset(N_CH, M=4, K=4, seed=seed)
            W_zf = wmmse_solver = zero_forcing_beamforming(H, p_max=1.0)
            key0 = f"sigma{sigma}_s{seed}"
            if key0 in done:
                continue
            rec = {}
            # exact scan + WMMSE per channel
            for i in range(N_CH):
                t0 = time.time()
                Wz = wmmse_from_init(H[i:i + 1], W_zf[i:i + 1], sigma, 2000)
                r_zf = float(compute_sum_rate(Wz, H[i:i + 1], sigma))
                # the scan is seeded with the WMMSE solution itself, the same
                # rule the reference table uses, so its gap is real by
                # construction
                W_seed = Wz
                r_ms = r_zf
                g_ms = achieved_sinrs(H[i].numpy(), Wz[0].numpy(), sigma)
                gen = torch.Generator().manual_seed(seed * 1000 + i)
                for r_i in range(N_RESTARTS):
                    W0 = (torch.randn(1, 4, 4, dtype=H[i:i + 1].dtype,
                                      generator=gen)
                          / np.sqrt(4))
                    Wr = wmmse_from_init(H[i:i + 1], W0, sigma, RESTART_ITERS)
                    r_r = float(compute_sum_rate(Wr, H[i:i + 1], sigma))
                    if r_r > r_ms:
                        r_ms, g_ms = r_r, achieved_sinrs(H[i].numpy(),
                                                         Wr[0].numpy(), sigma)
                ex = best_linear_rate_exhaustive(H[i].numpy(), W_seed[0].numpy(),
                                                 1.0, sigma,
                                                 grid=5, bisect_iters=16,
                                                 refine_iters=12)
                rec[f"ch{i}"] = {
                    "exact": ex["rate"], "wmmse_zf": r_zf,
                    "wmmse_best_restart": r_ms,
                    "gap_zf": ex["rate"] - r_zf,
                    "gap_restart": ex["rate"] - r_ms,
                    "active_users_exact": int(np.sum(np.array(ex["targets"]) > 1e-9))
                                          if ex["targets"] else None,
                    "seconds": time.time() - t0,
                }
                c = rec[f"ch{i}"]
                print(f"sigma{sigma} s{seed} ch{i}: exact {c['exact']:.5f} "
                      f"zf {c['wmmse_zf']:.5f} restart {c['wmmse_best_restart']:.5f} "
                      f"active {c['active_users_exact']} {c['seconds']:.0f}s",
                      flush=True)
            done[key0] = rec
            json.dump(done, open(OUT, "w"), indent=2)
    print("done")


if __name__ == "__main__":
    main()
