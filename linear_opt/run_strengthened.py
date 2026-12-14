"""Re-derive every table instance under the strengthened optimum estimator.

The single-seed boundary scan can miss optima that random-restart WMMSE finds
(found first at (4,4), then seen in the multistart data at (8,4) as well), and
the WMMSE reference itself needs a convergence-budget check at load. For every
instance of the reference table this runner produces

  R* = max( deep WMMSE from the ZF warm start (2000 iters),
            best of R random-restart WMMSE endpoints (500 iters each),
            boundary scans seeded at the deep-ZF endpoint and, when it beats
            it, at the best restart endpoint )

Every term is a feasible point or a scan seeded at one, so the max is a lower
bound on the true class optimum. Scans are skipped at M=16, where they cost
~10 min per channel; the restart terms still bound the optimum from below.
The headroom is reported against the deep reference, so a convergence-budget
artefact cannot masquerade as structure.
"""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, "..")
from baselines import wmmse_step, zero_forcing_beamforming
from best_linear import best_linear_rate_exhaustive, best_linear_rate_k2_refined, \
    best_linear_rate_k3, best_linear_rate_general, achieved_sinrs
from data_generator import generate_channel_dataset, compute_sum_rate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_strengthened.json")
R_RESTARTS = 20
RESTART_ITERS = 500
DEEP_ITERS = 2000


# original channel count per cell: torch.randn's CPU stream depends on the
# tensor size, so a dataset of N=3 does not contain the first channels of a
# dataset of N=5. The keys must map to the same channels the sweeps drew.
N_MAP = {(4, 2): 6, (8, 2): 6, (16, 2): 4, (4, 3): 4, (8, 3): 3,
         (4, 4): 5, (8, 4): 5}


def load_instances():
    """Every table instance: key, M, K, seed, channel, and the old wmmse rate."""
    seen = {}
    for fname in ("results_exhaustive.json", "results_sweep.json",
                  "results_sweep2.json", "results_extra.json"):
        path = os.path.join(HERE, fname)
        if not os.path.exists(path):
            continue
        for key, rec in json.load(open(path)).items():
            if rec.get("kind") == "resolution":
                continue
            seen.setdefault(key, rec)
    return seen


def run_wmmse(H_one, W0, sigma, iters):
    W = W0
    for _ in range(iters):
        W = wmmse_step(W, H_one, noise_var=sigma, p_max=1.0)
    return W


def boundary_scan(h, W_seed, sigma, K, grid):
    if K == 2:
        return best_linear_rate_k2_refined(h, W_seed, 1.0, sigma, grid=grid)
    if K == 3:
        return best_linear_rate_k3(h, W_seed, 1.0, sigma, grid=grid,
                                   bisect_iters=14, refine_iters=8)
    if K == 4:
        return best_linear_rate_exhaustive(h, W_seed, 1.0, sigma, grid=grid,
                                           bisect_iters=14, refine_iters=8)
    return best_linear_rate_general(h, W_seed, 1.0, sigma)


def main() -> None:
    # optional shard spec, e.g. "16" or "8:2,3": restrict to one M (and,
    # after the colon, a K list) so several processes can share the work;
    # each shard writes its own output file and the aggregation step merges them all.
    spec = sys.argv[1] if len(sys.argv) > 1 else ""
    out = OUT
    if spec:
        parts = spec.split(":")
        want_m = int(parts[0])
        want_k = {int(k) for k in parts[1].split(",")} if len(parts) > 1 else None
        out = OUT.replace(".json", f"_m{spec.replace(':', '_')}.json")
    done = json.load(open(out)) if os.path.exists(out) else {}
    instances = load_instances()
    if spec:
        instances = {k: v for k, v in instances.items()
                     if v["M"] == want_m
                     and (want_k is None or v["K"] in want_k)}
    print(f"{len(instances)} table instances to re-derive", flush=True)
    for key, old in sorted(instances.items()):
        if key in done:
            continue
        M, K, seed, ch = old["M"], old["K"], old["seed"], old["channel"]
        sigma = 0.1
        n_ch = N_MAP[(M, K)]
        if ch >= n_ch:
            raise KeyError(f"{key}: channel {ch} outside the original N={n_ch}")
        H, _ = generate_channel_dataset(n_ch, M=M, K=K, seed=seed)
        H_one = H[ch:ch + 1]
        t0 = time.time()
        W_deep = run_wmmse(H_one, zero_forcing_beamforming(H_one, p_max=1.0),
                           sigma, DEEP_ITERS)
        r_deep = float(compute_sum_rate(W_deep, H_one, sigma))
        g_deep = achieved_sinrs(H[ch].numpy(), W_deep[0].numpy(), sigma)
        r_ms, g_ms, W_ms = r_deep, g_deep, W_deep
        gen = torch.Generator().manual_seed(104729 * seed + ch)
        for _ in range(R_RESTARTS):
            W0 = torch.randn(1, M, K, dtype=H_one.dtype, generator=gen) / np.sqrt(M)
            Wr = run_wmmse(H_one, W0, sigma, RESTART_ITERS)
            r_r = float(compute_sum_rate(Wr, H_one, sigma))
            if r_r > r_ms:
                r_ms, g_ms, W_ms = r_r, achieved_sinrs(H[ch].numpy(),
                                                       Wr[0].numpy(), sigma), Wr
        scans = {}
        if M <= 8:
            grid = {2: 8, 3: 6, 4: 5}.get(K, 4)
            ex = boundary_scan(H[ch].numpy(), W_deep[0].numpy(), sigma, K, grid)
            scans["deep"] = ex["rate"]
            if r_ms > r_deep + 1e-9:
                ex2 = boundary_scan(H[ch].numpy(), W_ms[0].numpy(), sigma, K, grid)
                scans["restart"] = ex2["rate"]
        r_opt = max(r_deep, r_ms, *scans.values())
        done[key] = {
            "M": M, "K": K, "seed": seed, "channel": ch,
            "wmmse_old": old["wmmse"], "wmmse_deep": r_deep,
            "wmmse_best_restart": r_ms,
            "scan_deep": scans.get("deep"), "scan_restart": scans.get("restart"),
            "opt_lower_bound": r_opt,
            "headroom_deep": r_opt - r_deep,
            "headroom_old": r_opt - old["wmmse"],
            "seconds": time.time() - t0,
        }
        d = done[key]
        json.dump(done, open(out, "w"), indent=2)
        print(f"{key:22s} old {d['wmmse_old']:9.5f} deep {r_deep:9.5f} "
              f"restart {r_ms:9.5f} opt {r_opt:9.5f} "
              f"headroom {d['headroom_deep']:+.2e} {time.time()-t0:.0f}s",
              flush=True)
    print("done:", len(done))


if __name__ == "__main__":
    main()
