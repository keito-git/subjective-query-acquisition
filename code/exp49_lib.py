"""Exact finite-population normaliser for 0/1 queries.
Items i in a sample of size n WITHOUT replacement from N, T of them with g=1. Outputs Y (scaled to [0,1]) satisfy
E[Y|g=0]=u0, E[Y|g=1]=u1. For a fixed lam:  E prod(1+lam(Y_i-mu)) = E_{H~Hyp(N,T,n)} x1^H x0^(n-H) =: D(T,lam) <= 1,
x_g = 1+lam(u_g-mu). Hence prod(...)/D(T,lam) has expectation EXACTLY 1: a valid e-value that contains the finite
population correction (at n=N only within-item noise is left). D=1 gives the older Maclaurin version."""
import numpy as np
from scipy.special import gammaln, logsumexp
AL = .05
def lc(a, b): return gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)

class FPC:
    def __init__(s, N, n, lo, R, v0, fpc=True, C=(.5, 1, 2), cap=.75):
        s.N, s.n, s.lo, s.R, s.fpc, s.cap = N, n, lo, R, fpc, cap; s.u0, s.u1 = -lo / R, (1 - lo) / R
        s.lam = np.array(C) * np.sqrt(2 * np.log(2 / AL) / (n * max(v0 / R ** 2, 1e-9)))
    def lams(s, T):
        mu = s.u0 + T / s.N / s.R; return mu, np.r_[np.minimum(s.lam, s.cap / max(mu, 1e-12)), -np.minimum(s.lam, s.cap / max(1 - mu, 1e-12))]
    def logD(s, T, mu, l):
        if not s.fpc: return np.zeros(len(l))
        H = np.arange(max(0, s.n - (s.N - T)), min(s.n, T) + 1); w = lc(T, H) + lc(s.N - T, s.n - H) - lc(s.N, s.n)
        return logsumexp(w[None] + np.outer(np.log1p(l * (s.u1 - mu)), H) + np.outer(np.log1p(l * (s.u0 - mu)), s.n - H), axis=1)
    def logW(s, T, f):
        """f(mu, lams) -> sum_i log(1+lam(Y_i-mu)) for each lam."""
        mu, l = s.lams(T); return logsumexp(f(mu, l) - s.logD(T, mu, l)) - np.log(len(l))
    def ci(s, f, c):
        """Integers T around centre c with W < 1/alpha (outer bisection on each side)."""
        th = np.log(1 / AL); c = int(np.clip(round(c), 0, s.N)); out = []
        for end in (0, s.N):
            a, b = c, end
            if s.logW(b, f) < th: out.append(b); continue
            while abs(a - b) > 1:
                z = (a + b) // 2
                if s.logW(z, f) < th: a = z
                else: b = z
            out.append(a)
        return out

def emp(y):
    u, c = np.unique(y, return_counts=True); return lambda mu, l: (np.log1p(np.outer(l, u - mu)) * c).sum(1)
def det(p, y, n): return lambda mu, l: n * (np.log1p(np.outer(l, y - mu)) * p).sum(1)
def veff(var, g_var, n, N): return max((1 - n / N) * g_var + (var - g_var), 1e-7)   # (1-n/N) S^2 + within-item variance
