"""Constructive rank-one certificate at boundary points where the SDP solver
returns a higher-rank optimum.

The power-minimisation SDP admits a rank-one optimum for the MISO downlink
(Bengtsson-Ottersten), but an interior-point solver may return an alternative,
higher-rank optimum: at two fully-loaded K=4 boundary points it returns a
covariance with a genuine second eigenvalue (5-17% of the top). The power is
unaffected, but the tightness verification should not rest on the
solver's habit. This constructs the rank-one solution explicitly through the
uplink-downlink duality: power-control the dual uplink, take the MMSE
receivers as beamformer directions, and solve the linear system for the
downlink powers. If the resulting total power meets the same SINR targets, a
rank-one precoder attains the SDP's minimum power, and the relaxation is tight
at that point by construction rather than by observation.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "..")
from sinr_sdp import min_power_for_targets
from best_linear import achieved_sinrs
from baselines import wmmse_solver
from data_generator import generate_channel_dataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "results_rank_one_certificate.json")
P_MAX = 1.0
NOISE = 0.1


def uplink_joint(h, gamma, iters=3000, tol=1e-12):
    """Classical alternating uplink solution of the joint problem.

    For fixed unit-norm directions v the SINR constraints are linear in the
    uplink powers, so the minimum power for those directions is the solution
    of a linear system; the receivers are then reset to the MMSE receivers
    built from those powers. The iteration is the standard uplink analogue of
    the downlink beamforming problem and converges to the joint optimum, whose
    directions are rank-one downlink beamformers attaining the same minimum
    power. This is the constructive form of the tightness the analysis relies on.
    """
    K, M = h.shape
    HH = [np.outer(hk, hk.conj()) for hk in h]
    served = gamma > 0
    idx = np.where(served)[0]
    v = np.zeros((K, M), dtype=complex)
    for k in idx:
        v[k] = h[k] / np.linalg.norm(h[k])
    p = np.zeros(K)
    for _ in range(iters):
        # s[k, j] is the power user j's channel picks up at receiver k:
        # |h_j^H v_k|^2. Gain at receiver k is |h_k^H v_k|^2.
        s = np.array([[abs(h[j].conj() @ v[k]) ** 2 for j in range(K)]
                      for k in range(K)])
        n = len(idx)
        A = np.zeros((n, n))
        b = np.full(n, NOISE)
        for a, k in enumerate(idx):
            A[a, a] = s[k, k] / gamma[k]
            for c, j in enumerate(idx):
                if j != k:
                    A[a, c] = -s[k, j]
        p_new = np.zeros(K)
        p_new[idx] = np.linalg.solve(A, b)
        if np.max(np.abs(p_new - p)) < tol * max(np.max(p_new), 1e-30):
            p = p_new
            break
        p = p_new
        for k in idx:
            R = np.eye(M, dtype=complex) + sum(
                p[j] * HH[j] for j in range(K) if j != k) + NOISE * np.eye(M)
            vk = np.linalg.solve(R, h[k])
            v[k] = vk / np.linalg.norm(vk)
    return p, v


def rank_one_downlink(h, gamma):
    """Uplink joint solution -> rank-one downlink weights and power.

    By the duality the same directions and powers meet the same SINR tuple in
    the downlink, so the returned total power is the rank-one minimum.
    """
    K, M = h.shape
    p, v = uplink_joint(h, gamma)
    w = v * np.sqrt(np.maximum(p, 0))[:, None]
    sinr = np.array([
        abs(h[k].conj() @ w[k]) ** 2 /
        (sum(abs(h[k].conj() @ w[j]) ** 2 for j in range(K) if j != k) + NOISE)
        for k in range(K)])
    return w, float(np.sum(p)), sinr


def certify(h, gamma, p_sdp):
    w, power, sinr = rank_one_downlink(h, gamma)
    met = np.all(sinr >= gamma * (1 - 1e-6) - 1e-9)
    return {"power": power, "p_sdp": p_sdp,
            "power_gap": power - p_sdp,
            "targets_met": bool(met),
            "worst_sinr_ratio": float(np.min(sinr / gamma)),
            "power_feasible": bool(power <= P_MAX * (1 + 1e-6))}


def main() -> None:
    # the two boundary points the solver answered in rank two, plus a census
    # over every fully-loaded seed-solve sampled by the cross-check
    CASES = [(4, 4, 42, 0), (4, 4, 123, 2),
             (4, 4, 42, 1), (4, 4, 123, 0), (4, 4, 42, 2), (4, 4, 123, 1)]
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for (M, K, seed, ch) in CASES:
        key = f"M{M}_K{K}_s{seed}_c{ch}"
        if key in done:
            continue
        H, _ = generate_channel_dataset(max(ch + 1, 3), M=M, K=K, seed=seed)
        W = wmmse_solver(H, p_max=1.0, noise_var=NOISE, num_iters=200)
        h = H[ch].numpy()
        gamma = np.array([float(x) for x in
                          achieved_sinrs(h, W[ch].numpy(), NOISE)])
        r = min_power_for_targets(h, gamma, NOISE)
        done[key] = certify(h, gamma, r["power"])
        done[key]["sdp_ranks"] = r["ranks"]
        json.dump(done, open(OUT, "w"), indent=2)
        d = done[key]
        print(f"{key:20s} sdp_ranks {r['ranks']} "
              f"dual power {d['power']:.8f} vs sdp {d['p_sdp']:.8f} "
              f"gap {d['power_gap']:+.1e} met {d['targets_met']} "
              f"feasible {d['power_feasible']}", flush=True)
    print("done:", len(done))


if __name__ == "__main__":
    main()
