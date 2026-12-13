"""Lee & Valiant (SODA 2021, Sec. 7.1) adapted to a finite panel (our re-implementation, not the authors' code).
Their constraints: E[a | random positive item] = 1 and E[a | random negative item] = 0 with KNOWN conditional
distributions h+, h- (here: the planning prior split by g). Ours: E[a | K] = g(K) for EVERY K.
Both minimise variance x cost for the planning prior, so the only difference is the family of distributions over which
the estimator is unbiased. LV is solved as their LP (Fig. 4): maximise sum_s P_s tau_s r_s^2 at unit expected cost.
Exact RMSE/bias in items under the target. Planning priors: the target itself, transfer, neutral, DICES, flat;
plus a controlled shift: mass moved towards the majority boundary."""
import cvxpy as cp, numpy as np, pandas as pd
from acq import optimize, queries
from exp2_analyze import RES
from exp9_semantics_cost import datasets
from exp24_lib import load, hist, SP, M, SRC
N = 3110; H = SP.H; S = len(SP.m); Ls = (600, 2400, 9600, 38400)

def lv(g, pi):
    """Their LP over stopping rules (scaled by 1/n0), then the closed-form output values (Lemma 22)."""
    rho = g @ pi; hp, hm = H @ (pi * g) / rho, H @ (pi * (1 - g)) / (1 - rho); P = H @ pi; r2 = (hp - hm) ** 2 / P
    tau, c, b0 = cp.Variable(S, nonneg=True), cp.Variable(S, nonneg=True), cp.Variable(nonneg=True); e0 = np.eye(S)[0]
    cp.Problem(cp.Maximize(r2 @ tau), [tau + c == b0 * e0 + SP.F @ c, c[SP.m == M] == 0, (P * SP.m) @ tau <= 1]).solve(solver="CLARABEL")
    t = np.maximum(tau.value, 0) / b0.value; a = rho + (hp - hm) / P / (t @ r2); return t, a

def score(t, a, g, pi):
    e = SP.evaluate(t, a, g, pi); b = e["mean"] - g @ pi; return N * b, [N * np.sqrt(b ** 2 + e["var"] * e["cost"] / L) for L in Ls], e

