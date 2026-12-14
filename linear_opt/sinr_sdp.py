"""Bengtsson--Ottersten: minimum power for a set of SINR targets, by SDP.

Given targets gamma_k, minimize the total power over beamformers such that every
user reaches its target:

    min sum_k tr(Q_k)   s.t.  h_k^H Q_k h_k / gamma_k >= sum_{j!=k} h_k^H Q_j h_k + sigma^2,
                              Q_k >= 0.

For the MISO downlink this relaxation is known to admit a rank-one optimum, which
is why it characterises the achievable SINR region of linear precoding exactly. If
that holds numerically here, then the best linear sum rate is the solution of
    max_gamma sum_k log2(1 + gamma_k)   s.t.   P_min(gamma) <= P,
and the outer problem is only K-dimensional -- tractable for small K. That turns
'the best linear precoder' from an open non-convex problem into something we can
certify per instance.
"""
import numpy as np


class InfeasibleSolution(RuntimeError):
    """The solver's answer does not meet the constraints it was given."""


def min_power_for_targets(h: np.ndarray, targets: np.ndarray,
                          noise_var: float = 0.1,
                          solver: str = "CLARABEL") -> dict:
    """Minimum total power meeting the SINR targets.

    h : (K, M) channel, one row per single-antenna user.
    Returns the power, the covariance matrices and their ranks.
    The solver argument exists for the cross-check: every reported number
    is CLARABEL's, and re-solving a sample with SCS certifies the answers are
    not an artefact of one interior-point implementation.
    """
    import cvxpy as cp
    h = np.asarray(h, dtype=np.complex128)
    K, M = h.shape
    targets = np.asarray(targets, dtype=np.float64)
    if targets.shape != (K,):
        raise ValueError(f"expected {K} targets, got {targets.shape}")

    Q = [cp.Variable((M, M), hermitian=True) for _ in range(K)]
    cons = [Qk >> 0 for Qk in Q]
    for k in range(K):
        Gk = np.outer(h[k], h[k].conj())          # h_k h_k^H
        interference = sum(cp.real(cp.trace(Gk @ Q[j])) for j in range(K) if j != k)
        # Written as a product, not a quotient: a zero target is a legitimate
        # probe (it means 'this user is not being served') and dividing by it
        # makes the program infeasible.
        cons.append(cp.real(cp.trace(Gk @ Q[k]))
                    >= targets[k] * (interference + noise_var))
    prob = cp.Problem(cp.Minimize(sum(cp.real(cp.trace(Q[k])) for k in range(K))),
                      cons)
    for tol in (1e-8, 1e-7, 1e-6):
        try:
            if solver == "SCS":
                prob.solve(solver=cp.SCS, eps=tol, max_iters=200000)
            else:
                prob.solve(solver=cp.CLARABEL, tol_gap_abs=tol, tol_gap_rel=tol,
                           tol_feas=tol, max_iter=800)
        except Exception:                                   # noqa: BLE001
            continue
        if prob.status == "optimal":
            break
    if prob.status not in ("optimal", "optimal_inaccurate") or prob.value is None:
        return {"power": np.inf, "status": prob.status, "ranks": None,
                "Q": None}
    Qs = [np.asarray(Qk.value) for Qk in Q]
    # A returned solution is only usable if it actually meets the targets. The
    # solver reports optimal_inaccurate on some channels and can hand back a
    # point that violates them; accepting it silently makes the minimum power too
    # low, which makes every rate built on it too high. One such solve is how an
    # extraction step appeared to produce SINRs a thousand times too small.
    reached = achieved_sinr(h, Qs, noise_var)
    if np.any(reached < targets * (1 - 1e-4) - 1e-6):
        raise InfeasibleSolution(
            f"solver returned a point that misses the targets: reached "
            f"{np.round(reached, 4)} against {np.round(targets, 4)}")
    # Threshold relative to the strongest eigenvalue, with enough slack for an
    # interior-point residual: at 1e-8 a rank-one matrix reported rank six.
    ranks = []
    for Qk in Qs:
        ev = np.linalg.eigvalsh(Qk)
        top = float(np.max(np.abs(ev))) if ev.size else 0.0
        ranks.append(int(np.sum(ev > 1e-6 * max(top, 1e-12))))
    return {"power": float(prob.value), "status": prob.status, "ranks": ranks,
            "Q": Qs}


def achieved_sinr(h: np.ndarray, Q: list, noise_var: float = 0.1) -> np.ndarray:
    """SINR per user for a set of covariances."""
    h = np.asarray(h, dtype=np.complex128)
    K = h.shape[0]
    out = np.zeros(K)
    for k in range(K):
        Gk = np.outer(h[k], h[k].conj())
        sig = np.real(np.trace(Gk @ Q[k]))
        intf = sum(np.real(np.trace(Gk @ Q[j])) for j in range(K) if j != k)
        out[k] = sig / (intf + noise_var)
    return out
