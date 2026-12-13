"""Outward-rounded certificate.
enclose(): integer interval arithmetic with scale 2^-400 and floor/ceil at every step, for the procedure that is ACTUALLY executed:
  stop with probability P(U < p) where U = k/2^53 (numpy random()), i.e. ceil(p*2^53)/2^53, and output the stored double y(s).
Returns, for the group g = j, an interval [lo_j, hi_j] that contains E[y|K] for every K with g(K) = j, also for the rounded output 1[U < y].
CertE: the interval of Theorem 8 with these one-sided bounds and a slack that covers the evaluation error of log W."""
import numpy as np
from math import comb, ldexp, nextafter, inf
from fractions import Fraction as Fr
from scipy.special import logsumexp
from exp61_lib import lc, AL
from exp68_lib import CertT
SC = 400; ONE = 1 << SC; B53 = 1 << 53
def exact(v): n, d = float(v).as_integer_ratio(); return n, d            # a double is an exact dyadic rational
def fl(n, d): return n // d
def ce(n, d): return -((-n) // d)
def exec_p(p): n, d = exact(p); return ce(n * B53, d)                    # P(U<p) * 2^53, exact integer
def down(z): return nextafter(float(Fr(z, ONE)), -inf)
def up(z): return nextafter(float(Fr(z, ONE)), inf)
def means(M, stop, Y):
    """Y: list of output tables (doubles, or integers / 2^53 for rounded outputs given as ('b', table)). Enclosures of E[Y|K] for all K."""
    ix = lambda i, j: i * (i + 1) // 2 + j; cl, ch = {}, {}; tl, th = {}, {}
    for i in range(M + 1):
        for j in range(i + 1):
            if i == 0: rl = rh = ONE
            else: rl = fl(j * cl.get((i-1, j-1), 0) + (i-j) * cl.get((i-1, j), 0), i); rh = ce(j * ch.get((i-1, j-1), 0) + (i-j) * ch.get((i-1, j), 0), i)
            p = B53 if i == M else min(B53, exec_p(stop[ix(i, j)])); tl[i, j], th[i, j] = fl(rl * p, B53), ce(rh * p, B53); cl[i, j], ch[i, j] = fl(rl * (B53 - p), B53), ce(rh * (B53 - p), B53)
    out = []
    for kind, tab in Y:
        lo, hi = [0] * (M + 1), [0] * (M + 1)
        for (i, j), a in tl.items():
            b = th[i, j]
            if b == 0: continue
            n, d = exact(tab[ix(i, j)]) if kind == "v" else (exec_p(tab[ix(i, j)]), B53); z = comb(M, i) * d
            if n == 0: continue
            for K in range(j, M - i + j + 1):
                h = comb(K, j) * comb(M - K, i - j) * n; u, v = (h * a, h * b) if h >= 0 else (h * b, h * a); lo[K] += fl(u, z); hi[K] += ce(v, z)
        out.append((lo, hi))
    return out
def enclose(M, stop, y, g):
    y = np.clip(np.asarray(y, float), 0, 1); R = means(M, stop, [("v", y), ("b", y)]); r = {}
    for j in (0, 1): Ks = [K for K in range(M + 1) if g[K] == j]; r[j] = (down(min(l[K] for l, _ in R for K in Ks)), up(max(h[K] for _, h in R for K in Ks)))
    return r
def residual_up(M, stop, a, g):
    (lo, hi), = means(M, stop, [("v", a)]); G = [Fr(float(v)) * ONE for v in g]; return up(max(max(h - G[K], G[K] - l) for K, (l, h) in enumerate(zip(lo, hi))))
class CertE(CertT):
    def __init__(s, N, n, lo, R, tp, tm, enc, slack):
        super().__init__(N, n, lo, R, tp, tm, 0.); s.enc, s.sl = enc, slack; pos = s.t > 0
        s.b1 = np.log(1 + s.t * np.where(pos, enc[1][1], enc[1][0])); s.b0 = np.log(1 + s.t * np.where(pos, enc[0][1], enc[0][0]))
    def logD(s, T):
        if T not in s.cache: s.calls += 1; H = np.arange(max(0, s.n - (s.N - T)), min(s.n, T) + 1); w = lc(T, H) + lc(s.N - T, s.n - H) - lc(s.N, s.n); s.cache[T] = logsumexp(w[None] + np.outer(s.b1, H) + np.outer(s.b0, s.n - H), axis=1)
        return s.cache[T]
    def ok(s, T, num): a, b = s.W(T, num); return np.logaddexp(a, b) - np.log(2) < np.log(1 / AL) + s.sl
    def ci(s, num):
        th = np.log(2 / AL) + s.sl; lo, hi = 0, s.N
        if s.W(0, num)[0] >= th:
            a, b = 0, s.N
            while b - a > 1: z = (a + b) // 2; a, b = (z, b) if s.W(z, num)[0] >= th else (a, z)
            lo = b
        if s.W(s.N, num)[1] >= th:
            a, b = 0, s.N
            while b - a > 1: z = (a + b) // 2; a, b = (a, z) if s.W(z, num)[1] >= th else (z, b)
            hi = a
        while lo <= hi and not s.ok(lo, num): lo += 1
        while hi >= lo and not s.ok(hi, num): hi -= 1
        return (lo, hi) if lo <= hi else None
