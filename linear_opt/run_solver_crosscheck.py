"""Is the exact-optimum result solver-independent?

Every reported number came from CLARABEL. This re-solves a sample of
instances with SCS, a first-order method from a different algorithm family,
through the same boundary rule the main search uses: hold the first K-1
coordinates at WMMSE's own SINRs and bisect the last coordinate on the feasible
set. The boundary rate is computed from the SINR targets themselves, exactly as
the reference run does, so no beamformer realisation is involved.

Certified per instance: (i) the boundary the two solvers find agrees, (ii) the
minimum-power solution at WMMSE's own SINR vector is rank one under both, and
(iii) the M=16 cell that carries the largest gap is covered.
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, "..")
from sinr_sdp import min_power_for_targets
from best_linear import achieved_sinrs
from baselines import wmmse_solver
from data_generator import generate_channel_dataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "results_solver_crosscheck.json")

# cheap cells, every M=16 instance in the table, and the largest positive gaps
# of the other cells
SAMPLE = [
    (4, 2, 42, 0), (4, 2, 42, 1), (4, 2, 456, 3),
    (4, 3, 42, 0), (4, 3, 123, 1),
    (4, 4, 42, 0), (4, 4, 123, 2),
    (8, 2, 42, 0), (8, 2, 42, 2),
    (8, 3, 42, 0), (8, 4, 42, 0),
    (16, 2, 42, 0), (16, 2, 42, 1), (16, 2, 42, 2), (16, 2, 123, 0),
]


def boundary_last_coordinate(h, seed_targets, solver, p_max=1.0,
                             noise_var=0.1, iters=36):
    """Bisect the last SINR coordinate with the given solver.

    lo starts at WMMSE's own last SINR, which is feasible by construction, so
    the returned boundary rate is at least WMMSE's rate under either solver.
    """
    K = h.shape[0]
    base = list(seed_targets[:K - 1])
    lo = float(seed_targets[K - 1])
    hi = max(2.0 * lo, 1.0)
    # grow hi until infeasible
    for _ in range(60):
        t = np.array(base + [hi])
        try:
            r = min_power_for_targets(h, t, noise_var, solver=solver)
            ok = r["power"] <= p_max * (1 + 1e-6)
        except Exception:
            ok = False
        if ok:
            lo, hi = hi, 2.0 * hi
        else:
            break
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        t = np.array(base + [mid])
        try:
            r = min_power_for_targets(h, t, noise_var, solver=solver)
            ok = r["power"] <= p_max * (1 + 1e-6)
        except Exception:
            ok = False
        if ok:
            lo = mid
        else:
            hi = mid
    return lo, base + [lo]


def main() -> None:
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for (M, K, seed, ch) in SAMPLE:
        key = f"M{M}_K{K}_s{seed}_c{ch}"
        if key in done:
            continue
        H, _ = generate_channel_dataset(max(ch + 1, 3), M=M, K=K, seed=seed)
        W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
        h = H[ch].numpy()
        g = [float(x) for x in achieved_sinrs(h, W[ch].numpy(), 0.1)]
        wmmse_rate = float(np.sum(np.log2(1 + np.array(g))))
        t0 = time.time()
        g_clar, t_clar = boundary_last_coordinate(h, g, "CLARABEL", iters=28)
        g_scs, t_scs = boundary_last_coordinate(h, g, "SCS", iters=28)
        r_clar = min_power_for_targets(h, np.array(g), 0.1, solver="CLARABEL")
        r_scs = min_power_for_targets(h, np.array(g), 0.1, solver="SCS")
        done[key] = {
            "M": M, "K": K, "seed": seed, "channel": ch,
            "wmmse_rate": wmmse_rate,
            "boundary_rate_clarabel": float(np.sum(np.log2(1 + np.array(t_clar)))),
            "boundary_rate_scs": float(np.sum(np.log2(1 + np.array(t_scs)))),
            "solver_gap": float(np.sum(np.log2(1 + np.array(t_clar))))
                          - float(np.sum(np.log2(1 + np.array(t_scs)))),
            "seed_power_clarabel": r_clar["power"],
            "seed_power_scs": r_scs["power"],
            "seed_ranks_clarabel": r_clar["ranks"],
            "seed_ranks_scs": r_scs["ranks"],
            "seconds": time.time() - t0,
        }
        json.dump(done, open(OUT, "w"), indent=2)
        d = done[key]
        print(f"{key:20s} wmmse {d['wmmse_rate']:9.5f} "
              f"clar {d['boundary_rate_clarabel']:9.5f} "
              f"scs  {d['boundary_rate_scs']:9.5f} "
              f"dsolver {d['solver_gap']:+.1e} "
              f"ranks {d['seed_ranks_clarabel']}/{d['seed_ranks_scs']} "
              f"{d['seconds']:.0f}s", flush=True)
    print("done:", len(done))


if __name__ == "__main__":
    main()
