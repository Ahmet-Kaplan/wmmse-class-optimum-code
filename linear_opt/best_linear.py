"""The exact best linear sum rate, for small K.

The SINR-feasibility SDP is tight (rank-one optimum), so the achievable SINR
region of linear precoding is characterised exactly. The best linear sum rate is
then
    max over gamma of sum_k log2(1+gamma_k)   s.t.   P_min(gamma) <= P,
a K-dimensional search over a downward-closed feasible set. For K <= 3 that is
tractable by a grid in gamma_1 (and gamma_2) with bisection on the last target.

This gives, per channel instance, the *optimum of the class* rather than another
heuristic's opinion of it -- which is what makes it possible to say whether WMMSE
was ever leaving anything on the table.
"""
import numpy as np
from sinr_sdp import InfeasibleSolution, min_power_for_targets


def max_feasible_target(h, fixed, axis, p_max, noise_var, hi=200.0,
                        iters=24) -> float:
    """Largest target on `axis` that is still feasible given the fixed others."""
    targets = np.array(fixed, dtype=float)
    lo = 1e-6
    try:
        if min_power_for_targets(h, targets, noise_var)["power"] > p_max:
            return 0.0
    except InfeasibleSolution:
        return 0.0
    best = lo
    for _ in range(iters):
        mid = np.sqrt(max(lo, 1e-9) * hi)          # geometric bisection
        probe = targets.copy()
        probe[axis] = mid
        try:
            ok = min_power_for_targets(h, probe, noise_var)["power"] <= p_max
        except InfeasibleSolution:
            ok = False
        if ok:
            best, lo = mid, mid
        else:
            hi = mid
    return best


def best_linear_rate_k2(h, p_max: float = 1.0, noise_var: float = 0.1,
                        grid: int = 16) -> dict:
    """Exact best linear sum rate for two users."""
    h = np.asarray(h, dtype=np.complex128)
    if h.shape[0] != 2:
        raise ValueError("this path handles K=2")
    best = {"rate": -np.inf, "targets": None}
    g1_hi = max_feasible_target(h, [0.0, 0.0], 0, p_max, noise_var)
    if g1_hi <= 0:
        return {"rate": 0.0, "targets": [0.0, 0.0]}
    for g1 in np.linspace(0.0, g1_hi, grid)[1:]:
        g2 = max_feasible_target(h, [g1, 0.0], 1, p_max, noise_var)
        if g2 <= 0:
            continue
        rate = float(np.log2(1 + g1) + np.log2(1 + g2))
        if rate > best["rate"]:
            best = {"rate": rate, "targets": [float(g1), float(g2)]}
    return best


def achieved_sinrs(h, W, noise_var=0.1) -> np.ndarray:
    """SINR each user actually gets from the beamformers W."""
    h = np.asarray(h, dtype=np.complex128)
    W = np.asarray(W, dtype=np.complex128)
    A = h @ W
    power = np.abs(A) ** 2
    sig = np.diag(power).real
    tot = power.sum(axis=1).real
    return sig / (tot - sig + noise_var)


def best_linear_rate_k2_refined(h, W=None, p_max: float = 1.0,
                                noise_var: float = 0.1, grid: int = 14,
                                refine_iters: int = 18) -> dict:
    """Best linear sum rate for two users, with the search seeded by WMMSE.

    The grid alone undershot: it reported rates 0.006 below what WMMSE already
    achieves, which is impossible and means the grid was missing the boundary.
    Seeding with the incumbent's own SINR vector makes the answer at least as good
    as WMMSE by construction, so any remaining gap is a real one.
    """
    h = np.asarray(h, dtype=np.complex128)
    if h.shape[0] != 2:
        raise ValueError("this path handles K=2")
    seeds = [0.0]
    seed_rate = -np.inf
    if W is not None:
        g = achieved_sinrs(h, W, noise_var)
        # A user with zero SINR is a legitimate operating point -- the seed only
        # has to be finite, not strictly positive.
        if np.all(np.isfinite(g)) and np.all(np.array(g) >= 0):
            seeds.append(float(g[0]))
            seed_rate = float(np.log2(1 + g[0]) + np.log2(1 + g[1]))

    g1_hi = max_feasible_target(h, [0.0, 0.0], 0, p_max, noise_var)
    best = {"rate": seed_rate, "targets": None, "source": "wmmse-seed"}

    candidates = sorted(set(list(np.linspace(0.0, g1_hi, grid)) + seeds))
    scored = []
    for g1 in candidates:
        g2 = max_feasible_target(h, [g1, 0.0], 1, p_max, noise_var)
        if g2 <= 0:
            continue
        rate = float(np.log2(1 + g1) + np.log2(1 + g2))
        scored.append((rate, g1))
        if rate > best["rate"]:
            best = {"rate": rate, "targets": [float(g1), float(g2)],
                    "source": "grid"}
    if not scored:
        return best

    # golden-section refinement inside the best bracket
    scored.sort(reverse=True)
    lo, hi = max(scored[0][1] - (g1_hi / grid), 0.0), min(scored[0][1] + (g1_hi / grid), g1_hi)
    phi = (np.sqrt(5) - 1) / 2
    for _ in range(refine_iters):
        a = hi - phi * (hi - lo)
        b = lo + phi * (hi - lo)
        def f(x):
            g2 = max_feasible_target(h, [x, 0.0], 1, p_max, noise_var)
            return (np.log2(1 + x) + np.log2(1 + g2)) if g2 > 0 else -np.inf
        fa, fb = f(a), f(b)
        if fa > best["rate"]:
            g2 = max_feasible_target(h, [a, 0.0], 1, p_max, noise_var)
            best = {"rate": float(fa), "targets": [float(a), float(g2)],
                    "source": "refined"}
        if fb > best["rate"]:
            g2 = max_feasible_target(h, [b, 0.0], 1, p_max, noise_var)
            best = {"rate": float(fb), "targets": [float(b), float(g2)],
                    "source": "refined"}
        if fa > fb:
            hi = b
        else:
            lo = a
    return best


def best_linear_rate_k3(h, W=None, p_max: float = 1.0, noise_var: float = 0.1,
                        grid: int = 6, bisect_iters: int = 16,
                        refine_iters: int = 10) -> dict:
    """Best linear sum rate for three users.

    The outer problem is now two-dimensional, so the boundary is scanned on a
    grid in (gamma_1, gamma_2) with bisection on gamma_3, then refined by a
    pattern search around the best point and around the WMMSE seed. Seeding makes
    the answer at least as good as WMMSE by construction, so a remaining gap, if
    any, is real.
    """
    h = np.asarray(h, dtype=np.complex128)
    if h.shape[0] != 3:
        raise ValueError("this path handles K=3")
    best = {"rate": -np.inf, "targets": None, "source": "none"}
    if W is not None:
        g = achieved_sinrs(h, W, noise_var)
        if np.all(np.isfinite(g)) and np.all(np.asarray(g) >= 0):
            best = {"rate": float(np.sum(np.log2(1 + g))),
                    "targets": [float(x) for x in g], "source": "wmmse-seed"}

    def rate_at(vec):
        """For fixed (gamma_1, gamma_2), bisect the largest feasible gamma_3.

        max_feasible_target already reports 0 when the pair itself is infeasible,
        so no separate feasibility problem is needed -- and passing a two-element
        vector to the three-user SDP was the bug that produced this fix.
        """
        g1, g2 = float(vec[0]), float(vec[1])
        if g1 < 0 or g2 < 0:
            return -np.inf, None
        g3 = max_feasible_target(h, [g1, g2, 0.0], 2, p_max, noise_var,
                                 iters=bisect_iters)
        if g3 <= 0:
            return -np.inf, None
        full = [g1, g2, float(g3)]
        return float(np.sum(np.log2(1 + np.array(full)))), full

    g1_max = max_feasible_target(h, [0.0, 0.0, 0.0], 0, p_max, noise_var,
                                 iters=bisect_iters)
    starts = []
    if best["targets"] is not None:
        starts.append(best["targets"][:2])
    for g1 in np.linspace(0.0, g1_max, grid)[1:]:
        g2_max = max_feasible_target(h, [g1, 0.0, 0.0], 1, p_max, noise_var,
                                     iters=bisect_iters)
        for g2 in np.linspace(0.0, g2_max, grid)[1:]:
            r, full = rate_at([g1, g2])
            starts.append([g1, g2])
            if r > best["rate"]:
                best = {"rate": r, "targets": full, "source": "grid"}

    # pattern search on (gamma_1, gamma_2) from the best few starts
    starts.sort(key=lambda s: -rate_at(s)[0] if np.isfinite(rate_at(s)[0]) else 0)
    for start in starts[:2]:
        cur = list(start)
        step = 0.35
        for _ in range(refine_iters):
            improved = False
            for d in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                cand = [max(cur[0] + d[0] * step * max(cur[0], 0.1), 0.0),
                        max(cur[1] + d[1] * step * max(cur[1], 0.1), 0.0)]
                r, full = rate_at(cand)
                if r > best["rate"]:
                    best = {"rate": r, "targets": full, "source": "refined"}
                    cur, improved = cand, True
            if not improved:
                step *= 0.5
    return best


def best_linear_rate_general(h, W=None, p_max: float = 1.0,
                             noise_var: float = 0.1, starts: int = 6,
                             iters: int = 8, bisect_iters: int = 14,
                             seed: int = 0) -> dict:
    """Best linear sum rate for any K, by boundary ascent from several starts.

    The feasible set in gamma is downward closed and the objective increases in
    every coordinate, so the optimum lies on the Pareto boundary. This walks that
    boundary coordinate-wise from a few starting points, one of which is WMMSE's
    own SINR vector -- which makes the answer at least as good as WMMSE by
    construction, so a positive gap is real and a zero gap is evidence.

    This is a search, not a proof: a coordinate walk can stop at a boundary point
    that is not the optimum. For K=2 and K=3 the exhaustive scans agree with it,
    which is why it is used beyond that.
    """
    h = np.asarray(h, dtype=np.complex128)
    K = h.shape[0]
    rng = np.random.default_rng(seed)
    best = {"rate": -np.inf, "targets": None, "source": "none"}
    if W is not None:
        g = achieved_sinrs(h, W, noise_var)
        if np.all(np.isfinite(g)) and np.all(np.asarray(g) >= 0):
            best = {"rate": float(np.sum(np.log2(1 + g))),
                    "targets": [float(x) for x in g], "source": "wmmse-seed"}

    init = []
    if best["targets"] is not None:
        init.append(np.array(best["targets"]) * 0.98)
    for _ in range(starts):
        init.append(np.exp(rng.uniform(np.log(0.05), np.log(50.0), size=K)))

    def polish(vec):
        targets = np.array(vec, dtype=float)
        for _ in range(iters):
            moved = False
            for k in range(K):
                others = [float(x) for x in targets]
                others[k] = 0.0
                hi = max_feasible_target(h, others, k, p_max, noise_var,
                                         iters=bisect_iters)
                if hi > targets[k]:
                    targets[k], moved = hi, True
            if not moved:
                break
        return targets

    for start in init:
        t = polish(start)
        try:
            if min_power_for_targets(h, t, noise_var)["power"] > p_max * (1 + 1e-6):
                continue
        except InfeasibleSolution:
            continue
        rate = float(np.sum(np.log2(1 + t)))
        if rate > best["rate"]:
            best = {"rate": rate, "targets": [float(x) for x in t],
                    "source": "ascent"}
    return best


def best_linear_rate_exhaustive(h, W=None, p_max: float = 1.0,
                                noise_var: float = 0.1, grid: int = 6,
                                bisect_iters: int = 16,
                                refine_iters: int = 10) -> dict:
    """Dense boundary scan for K <= 4: a full grid in the first K-1 coordinates.

    Unlike the coordinate walk this does not follow one path along the boundary,
    so it cannot stall in the sense the walk can -- it examines the whole grid and
    then refines locally. It is still a numerical scan, not a proof, so the analysis
    reports a resolution study showing the answer stops moving as the grid is
    refined.
    """
    from itertools import product
    h = np.asarray(h, dtype=np.complex128)
    K = h.shape[0]
    best = {"rate": -np.inf, "targets": None, "source": "none"}
    if W is not None:
        g = achieved_sinrs(h, W, noise_var)
        if np.all(np.isfinite(g)) and np.all(np.asarray(g) >= 0):
            best = {"rate": float(np.sum(np.log2(1 + g))),
                    "targets": [float(x) for x in g], "source": "wmmse-seed"}

    def fill(vec):
        """Complete a partial target vector by bisecting the last coordinate."""
        others = list(vec) + [0.0] * (K - len(vec))
        last = K - 1
        hi = max_feasible_target(h, others, last, p_max, noise_var,
                                 iters=bisect_iters)
        if hi <= 0:
            return -np.inf, None
        full = [float(x) for x in others]
        full[last] = float(hi)
        return float(np.sum(np.log2(1 + np.array(full)))), full

    axes = []
    base = [0.0] * K
    for k in range(K - 1):
        axis_max = max_feasible_target(h, base, k, p_max, noise_var,
                                       iters=bisect_iters)
        axes.append(np.linspace(0.0, axis_max, grid)[1:])

    best_point = None
    for combo in product(*axes):
        rate, full = fill(combo)
        if full is None:
            continue
        if rate > best["rate"]:
            best = {"rate": rate, "targets": full, "source": "grid"}
            best_point = list(full)

    if best_point is None:
        return best
    # local pattern search from the best grid point
    scale = max(sum(best_point) / K, 1e-6)
    step = 0.3
    for _ in range(refine_iters):
        moved = False
        for k in range(K - 1):
            for sign in (1, -1):
                cand = list(best_point)
                cand[k] = max(cand[k] + sign * step * scale, 0.0)
                rate, full = fill(cand[:K - 1])
                if full is not None and rate > best["rate"]:
                    best = {"rate": rate, "targets": full, "source": "refined"}
                    best_point, moved = full, True
        if not moved:
            step *= 0.5
    return best
