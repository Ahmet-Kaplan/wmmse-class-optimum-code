"""Is the achievable SINR set of linear precoding convex?

This single question decides whether a general-K theorem is available. Problem (2)
maximises the concave objective sum log2(1+gamma_k) over the feasible set
{gamma : P_min(gamma) <= P}. If that set is convex, then (2) is concave
maximisation over a convex set, every KKT point is a global optimum, and WMMSE's
stationarity would deliver the general result. If it is not convex, no such route
exists and the general statement has to stay a conjecture.

The probe is direct: draw pairs of feasible SINR vectors and test whether their
midpoint is still feasible.
"""
import numpy as np
from sinr_sdp import InfeasibleSolution, min_power_for_targets


def is_feasible(h, gammas, p_max=1.0, noise_var=0.1) -> bool:
    try:
        return min_power_for_targets(h, np.asarray(gammas, dtype=float),
                                     noise_var)["power"] <= p_max * (1 + 1e-6)
    except InfeasibleSolution:
        return False


def feasible_sinr_set_probe(h, p_max=1.0, noise_var=0.1, pairs=12,
                            seed=0) -> dict:
    """Fraction of feasible pairs whose midpoint leaves the feasible set."""
    rng = np.random.default_rng(seed)
    K = h.shape[0]
    found, violations = 0, 0
    details = []
    for _ in range(pairs):
        a = np.exp(rng.uniform(np.log(0.05), np.log(20.0), size=K))
        b = np.exp(rng.uniform(np.log(0.05), np.log(20.0), size=K))
        if not (is_feasible(h, a, p_max, noise_var)
                and is_feasible(h, b, p_max, noise_var)):
            continue
        found += 1
        mid = 0.5 * (a + b)
        ok = is_feasible(h, mid, p_max, noise_var)
        if not ok:
            violations += 1
            details.append({"a": a.tolist(), "b": b.tolist()})
    return {"pairs_tested": found, "violations": violations, "examples": details[:3]}


def min_power_convexity_probe(h, p_max=1.0, noise_var=0.1, pairs=12,
                              seed=0) -> dict:
    """Direct test: is P_min(midpoint) <= average of P_min at the two ends?

    Convexity of P_min is the property the theorem needs, and it is testable
    without ever leaving the region.
    """
    rng = np.random.default_rng(seed)
    K = h.shape[0]
    tested, violations, worst = 0, 0, 0.0
    for _ in range(pairs):
        a = np.exp(rng.uniform(np.log(0.05), np.log(20.0), size=K))
        b = np.exp(rng.uniform(np.log(0.05), np.log(20.0), size=K))
        try:
            pa = min_power_for_targets(h, a, noise_var)["power"]
            pb = min_power_for_targets(h, b, noise_var)["power"]
            pm = min_power_for_targets(h, 0.5 * (a + b), noise_var)["power"]
        except InfeasibleSolution:
            continue
        tested += 1
        slack = pm - 0.5 * (pa + pb)
        worst = max(worst, slack)
        if slack > 1e-6 * max(pa + pb, 1e-12):
            violations += 1
    return {"tested": tested, "violations": violations, "worst_excess": worst}


def radial_boundary(h, direction, p_max=1.0, noise_var=0.1, iters=22) -> float:
    """Largest r with P_min(r * direction) <= p_max.

    The feasible set is star-shaped about the origin (scaling the targets down
    never costs more power), so it is fully described by this radial function.
    """
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    lo, hi = 1e-9, 1.0
    while is_feasible(h, hi * d, p_max, noise_var) and hi < 1e6:
        hi *= 2.0
    for _ in range(iters):
        mid = np.sqrt(max(lo, 1e-12) * hi)
        if is_feasible(h, mid * d, p_max, noise_var):
            lo = mid
        else:
            hi = mid
    return lo


def radial_convexity_probe(h, n_dir=9, p_max=1.0, noise_var=0.1) -> dict:
    """A star-shaped set is convex iff 1/radial is convex in the direction.

    Sampling directions on the simplex and checking convexity of 1/rho along them
    is a discriminating test: interior midpoints cannot reveal a non-convex
    boundary, but the reciprocal of the radial function can.
    """
    K = h.shape[0]
    if K == 2:
        ts = np.linspace(0.02, 0.98, n_dir)
        dirs = [np.array([t, 1 - t]) for t in ts]
        param = ts
    else:
        rng = np.random.default_rng(7)
        dirs, param = [], []
        for _ in range(n_dir):
            u = rng.dirichlet(np.ones(K))
            dirs.append(u)
            param.append(float(u[0] / u.sum()))
    rho = np.array([radial_boundary(h, d, p_max, noise_var) for d in dirs])
    inv = 1.0 / np.maximum(rho, 1e-12)
    # convexity along a 1-D parameter: second differences must not be negative
    order = np.argsort(param)
    p_sorted = np.array(param)[order]
    inv_sorted = inv[order]
    worst, violations = 0.0, 0
    for i in range(1, len(p_sorted) - 1):
        h1 = p_sorted[i] - p_sorted[i - 1]
        h2 = p_sorted[i + 1] - p_sorted[i]
        if h1 <= 0 or h2 <= 0:
            continue
        # chord above the function?
        chord = (inv_sorted[i - 1] * h2 + inv_sorted[i + 1] * h1) / (h1 + h2)
        excess = inv_sorted[i] - chord
        worst = max(worst, excess)
        if excess > 1e-3 * max(inv_sorted[i], 1e-12):
            violations += 1
    return {"points": len(rho), "violations": violations, "worst_excess": worst,
            "radial": rho.tolist()}
