"""Certified finite-database interval.
(a) residual(stop, a, g): sup_K |E[a|K]-g(K)| for the stopping probabilities and outputs ACTUALLY executed (the stored doubles),
    recomputed with 80-digit decimals, so the solver tolerance does not enter. Evaluation error < 1e-60; we add 1e-30.
(b) e-values in t-form: prod(1+t*Y_i) / D_t(T), D_t(T) = E_{H~Hyp(N,T,n)}[(1+t*u1+|t|*eta)^H (1+t*u0+|t|*eta)^(n-H)], t > -1 fixed.
    E <= 1 at the true T. The numerator is free of T; D_t is increasing in T for t>0 and decreasing for t<0 (stochastic order of H).
(c) W = (W_plus + W_minus)/2 is tested at 1/alpha. {W < 1/alpha} is inside {W_plus < 2/alpha} and {W_minus < 2/alpha}, two
    one-sided sets whose ends are found by bisection (W_plus nonincreasing, W_minus nondecreasing in T). Walking inwards from them
    gives the exact hull of {W < 1/alpha} without scanning all T."""
import numpy as np
from decimal import Decimal as De, getcontext
from scipy.special import gammaln, logsumexp
getcontext().prec = 80; AL = .05; SLACK = 1e-12          # SLACK on the log scale guards double rounding of W

def residual(m, x, stop, a, g):
    M = int(m.max()); rs = np.zeros(M + 1, object); idx = lambda i, j: i * (i + 1) // 2 + j; c = {}; E = [De(0)] * (M + 1); tau = {}
    from math import comb
    for i in range(M + 1):
        for j in range(i + 1):
            r = De(1) if i == 0 else (De(j) * c.get((i - 1, j - 1), De(0)) + De(i - j) * c.get((i - 1, j), De(0))) / De(i)
            p = De(1) if i == M else De(float(stop[idx(i, j)])); tau[i, j] = r * p; c[i, j] = r - r * p
    for (i, j), t in tau.items():
        v = t * De(float(a[idx(i, j)]))
        if v == 0: continue
        z = De(comb(M, i))
        for K in range(j, M - i + j + 1): E[K] += v * De(comb(K, j) * comb(M - K, i - j)) / z
    return float(max(abs(E[K] - De(float(g[K]))) for K in range(M + 1))) + 1e-30

def lc(a, b): return gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)

class Cert:
    def __init__(s, N, n, lo, R, v0, p0, eta=0., C=(.5, 1, 2), cap=.75):
        """v0: planned variance of one output (with fpc), p0: planned share with g=1 (both from the plan only)."""
        s.N, s.n, s.eta = N, n, eta / R; s.u0, s.u1 = -lo / R, (1 - lo) / R; nu = s.u0 + p0 / R
        l = np.array(C) * np.sqrt(2 * np.log(2 / AL) / (n * max(v0 / R ** 2, 1e-9))); lp, lm = np.minimum(l, cap / nu), np.minimum(l, cap / (1 - nu))
        s.tp, s.tm = lp / (1 - lp * nu), -lm / (1 + lm * nu); s.t = np.r_[s.tp, s.tm]; s.k = len(C); s.cache = {}; s.calls = 0
    def logD(s, T):
        if T not in s.cache:
            s.calls += 1; N, n = s.N, s.n; H = np.arange(max(0, n - (N - T)), min(n, T) + 1)
            w = lc(T, H) + lc(N - T, n - H) - lc(N, n); b1, b0 = np.log(1 + s.t * s.u1 + abs(s.t) * s.eta), np.log(1 + s.t * s.u0 + abs(s.t) * s.eta)
            s.cache[T] = logsumexp(w[None] + np.outer(b1, H) + np.outer(b0, n - H), axis=1)
        return s.cache[T]
    def num(s, y): u, c = np.unique(y, return_counts=True); return np.log1p(np.outer(s.t, u)) @ c
    def W(s, T, num): z = num - s.logD(T) - np.log(s.k); return logsumexp(z[:s.k]), logsumexp(z[s.k:])
    def ok(s, T, num): a, b = s.W(T, num); return np.logaddexp(a, b) - np.log(2) < np.log(1 / AL) + SLACK
    def ci(s, num):
        th = np.log(2 / AL) + SLACK; lo, hi = 0, s.N
        if s.W(0, num)[0] >= th:                         # smallest T with W_plus < 2/alpha
            a, b = 0, s.N
            while b - a > 1: z = (a + b) // 2; a, b = (z, b) if s.W(z, num)[0] >= th else (a, z)
            lo = b
        if s.W(s.N, num)[1] >= th:                       # largest T with W_minus < 2/alpha
            a, b = 0, s.N
            while b - a > 1: z = (a + b) // 2; a, b = (a, z) if s.W(z, num)[1] >= th else (z, b)
            hi = a
        while lo <= hi and not s.ok(lo, num): lo += 1
        while hi >= lo and not s.ok(hi, num): hi -= 1
        return (lo, hi) if lo <= hi else None            # None: no T accepted (Algorithm 2 then returns the least-rejected T)
