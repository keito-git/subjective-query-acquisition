"""Query-driven acquisition: optimal within-item stopping policy + exactly unbiased estimator, by convex programming.

Item with K "yes" in a panel of M. Raters are drawn without replacement; state s = (m, x) after m raters, x "yes".
P(reach s and stop | K) = tau_s * h_s(K), h_s(K) = Hyp(x; M, K, m): tau depends on the policy only.
Flow: rho(0,0) = 1; c_s = rho_s - tau_s >= 0; rho(m,x) = x/m * c(m-1,x-1) + (m-x)/m * c(m-1,x).
Estimator: mean over items of a(s). Unbiased for EVERY panel-count distribution iff sum_s tau_s h_s(K) a_s = g(K).
With B = tau * a, E[a^2] = sum_s (h_s . pi) B_s^2 / tau_s is jointly convex in (B, tau); cost is linear in tau.
pi is only a planning prior: a wrong prior costs efficiency, never unbiasedness.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np
from scipy.stats import hypergeom


class Space:
    def __init__(self, M: int):
        self.M = M
        self.m = np.concatenate([np.full(m + 1, m) for m in range(M + 1)])
        self.x = np.concatenate([np.arange(m + 1) for m in range(M + 1)])
        self.id = {(a, b): i for i, (a, b) in enumerate(zip(self.m, self.x))}
        K = np.arange(M + 1)
        self.H = np.array([hypergeom.pmf(b, M, K, a) for a, b in zip(self.m, self.x)])  # states x (M+1)
        S = len(self.m); self.F = np.zeros((S, S))  # rho = e0 + F c
        for i, (a, b) in enumerate(zip(self.m, self.x)):
            if a > 0:
                if b > 0:
                    self.F[i, self.id[(a - 1, b - 1)]] = b / a
                if b < a:
                    self.F[i, self.id[(a - 1, b)]] = (a - b) / a

    def rho_tau(self, stop):
        """Forward pass: stop[s] = P(stop | at s)."""
        rho = np.zeros(len(self.m)); rho[0] = 1.0
        c = np.zeros_like(rho); c[0] = 1 - stop[0]
        for a in range(1, self.M + 1):
            i = np.where(self.m == a)[0]; rho[i] = self.F[i] @ c; c[i] = rho[i] * (1 - stop[i])
        return rho, rho * stop

    def best_a(self, tau, g, pi):
        """Minimum-variance unbiased coefficients for a given policy (under planning prior pi)."""
        on = tau > 1e-12; H = self.H[on]; P = np.maximum(H @ pi, 1e-12); w = np.sqrt(tau[on] / P)
        u, *_ = np.linalg.lstsq((H * w[:, None]).T, g, rcond=1e-11)  # sum_s w_s h_s(K) u_s = g, min ||u||
        a = np.zeros(len(tau)); a[on] = u * w / tau[on]
        return a, np.abs(self.H.T @ (tau * a) - g).max()

    def evaluate(self, tau, a, g, pi, c0=0.0, c1=1.0):
        q = tau * (self.H @ pi)
        return {"mean": q @ a, "var": q @ a ** 2 - (q @ a) ** 2, "cost": c0 + c1 * (q @ self.m)}


def optimize(sp: Space, g, pi, c0=0.0, c1=1.0, kappas=None, solver="CLARABEL"):
    """Minimise (variance per item) * (cost per item) over policies. Returns stop, tau, a and the curve over kappa."""
    S = len(sp.m); P = sp.H @ pi; Q = g @ pi; best = None; curve = []
    tau, B, t = cp.Variable(S, nonneg=True), cp.Variable(S), cp.Variable(S, nonneg=True); kap = cp.Parameter(nonneg=True)
    rho0 = np.zeros(S); rho0[0] = 1; c = cp.Variable(S, nonneg=True)
    cons = [tau + c == rho0 + sp.F @ c, c[sp.m == sp.M] == 0, sp.H.T @ B == g, (P * sp.m) @ tau <= kap,
            cp.SOC(tau + t, cp.vstack([2 * B, tau - t]))]  # B^2 <= tau t
    prob = cp.Problem(cp.Minimize(P @ t), cons)
    for k in (kappas if kappas is not None else np.geomspace(1.0, sp.M, 12)):
        kap.value = float(k)
        try:
            prob.solve(solver=solver)
        except cp.SolverError:
            continue
        if tau.value is None:
            continue
        ta, ca = np.maximum(tau.value, 0), np.maximum(c.value, 0); r = ta + ca
        stop = np.where(r > 1e-9, ta / np.maximum(r, 1e-300), 1.0); stop = np.where(stop < 1e-5, 0, np.where(stop > 1 - 1e-5, 1, stop))
        stop[sp.m == sp.M] = 1; _, tt = sp.rho_tau(stop); a, res = sp.best_a(tt, g, pi)
        if res > 1e-6:
            continue
        e = sp.evaluate(tt, a, g, pi, c0, c1); curve.append((k, e["cost"], e["var"], e["cost"] * e["var"]))
        if best is None or e["cost"] * e["var"] < best[0]:
            best = (e["cost"] * e["var"], stop, tt, a, e)
    return best, curve


def queries(M):
    K = np.arange(M + 1); p = K / M
    return {"population": p, "diversity": p * (1 - p), "majority": (K > M / 2).astype(float),
            "agree75": (p >= 0.75).astype(float), "contested": ((p >= 0.4) & (p <= 0.6)).astype(float)}
