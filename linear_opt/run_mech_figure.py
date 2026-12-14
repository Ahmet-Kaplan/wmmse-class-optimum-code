"""Per-user SINR profile of the headroom mechanism.

Recomputes one recorded headroom instance of the (4,4) cell under the exact
strengthened protocol (same N_MAP channel stream, same generator seed, same
iteration budgets) and records the achieved per-user SINR vector of the deep
single-start WMMSE run and of the certified optimum, which on this instance
is attained by WMMSE's own random restarts. The figure shows the mechanism:
the warm-started deep run converges to an all-active stationary point, while
the optimum deactivates users and redistributes their power.

Sanity gates: the recomputed rates must match the recorded
results_strengthened values to 1e-9, or the script refuses to write.
"""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, "..")
from baselines import wmmse_step, zero_forcing_beamforming
from best_linear import achieved_sinrs
from data_generator import generate_channel_dataset, compute_sum_rate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_mech_figure.json")

M, K, SEED, CH = 4, 4, 123, 2
SIGMA = 0.1
R_RESTARTS = 20
RESTART_ITERS = 500
DEEP_ITERS = 2000
N_MAP = {(4, 2): 6, (8, 2): 6, (16, 2): 4, (4, 3): 4, (8, 3): 3,
         (4, 4): 5, (8, 4): 5}


def run_wmmse(H_one, W0, sigma, iters):
    W = W0
    for _ in range(iters):
        W = wmmse_step(W, H_one, noise_var=sigma, p_max=1.0)
    return W


def main() -> None:
    n = N_MAP[(M, K)]
    H, _ = generate_channel_dataset(n, M=M, K=K, seed=SEED)
    H_one = H[CH:CH + 1]
    W_deep = run_wmmse(H_one, zero_forcing_beamforming(H_one, p_max=1.0),
                       SIGMA, DEEP_ITERS)
    r_deep = float(compute_sum_rate(W_deep, H_one, SIGMA))
    g_deep = achieved_sinrs(H[CH].numpy(), W_deep[0].numpy(), SIGMA)

    r_ms, g_ms = r_deep, g_deep
    gen = torch.Generator().manual_seed(104729 * SEED + CH)
    for _ in range(R_RESTARTS):
        W0 = torch.randn(1, M, K, dtype=H_one.dtype, generator=gen) / np.sqrt(M)
        Wr = run_wmmse(H_one, W0, SIGMA, RESTART_ITERS)
        r_r = float(compute_sum_rate(Wr, H_one, SIGMA))
        if r_r > r_ms:
            r_ms = r_r
            g_ms = achieved_sinrs(H[CH].numpy(), Wr[0].numpy(), SIGMA)

    rec_path = os.path.join(HERE, "results_strengthened_m4.json")
    rec = json.load(open(rec_path))[f"M{M}_K{K}_s{SEED}_c{CH}"]
    for name, mine, theirs in (("deep", r_deep, rec["wmmse_deep"]),
                               ("restart", r_ms, rec["wmmse_best_restart"]),
                               ("opt", max(r_deep, r_ms),
                                rec["opt_lower_bound"])):
        if abs(mine - theirs) > 1e-9:
            raise SystemExit(f"sanity gate failed for {name}: "
                             f"{mine!r} vs recorded {theirs!r}")

    json.dump({"M": M, "K": K, "seed": SEED, "channel": CH,
               "sigma": SIGMA,
               "wmmse_deep_rate": r_deep, "wmmse_deep_sinrs": list(g_deep),
               "opt_rate": max(r_deep, r_ms), "opt_sinrs": list(g_ms),
               "gap": max(r_deep, r_ms) - r_deep,
               "attained_by": "wmmse-restarts"},
              open(OUT, "w"), indent=1)
    print("wrote", OUT)
    print("deep SINRs:", [round(v, 6) for v in g_deep])
    print("opt  SINRs:", [round(v, 6) for v in g_ms])


if __name__ == "__main__":
    main()
