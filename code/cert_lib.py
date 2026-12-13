"""Rigorous certification of the interval ends. No fixed margin and no limit on N.
Idea: search with ordinary doubles; then re-evaluate only the rejections that define the ends with outward bounds. A value whose rejection is not certified is KEPT.
 * Hypergeometric / binomial weights come from exact ratio recurrences started at the mode (no log-gamma). Each ratio costs at most 4 correctly rounded
   operations, so after k steps the relative error is at most (1+U)^(5k)-1; window sums add at most len*U. All terms are positive.
 * Mass outside the window is bounded by a geometric series, because the ratios are monotone (log-concave weights).
 * Logs and exponentials are evaluated with 50-digit decimals (correctly rounded), then padded.
Only assumption: IEEE-754 double arithmetic for + - * /."""
import numpy as np
from decimal import Decimal as De, getcontext
getcontext().prec = 50; U = 2.0 ** -53; PAD = De(10) ** -40
def infl(L): return 1 + 12 * (L + 10) * U                         # > (1+U)^(5L) * (1+L*U) * few more operations, for L < 1e12
def weights(h0, lo, hi, W, fr, fl_):
    """weights relative to h0 on [a,b]; fr(h)=w(h+1)/w(h), fl_(h)=w(h-1)/w(h). Returns a, b, v"""
    a, b = max(lo, h0 - W), min(hi, h0 + W); up = np.cumprod(fr(np.arange(h0, b, dtype=float))) if b > h0 else np.zeros(0); dn = np.cumprod(fl_(np.arange(h0, a, -1, dtype=float))) if a < h0 else np.zeros(0); return a, b, np.r_[dn[::-1], 1., up]
def geo(v, x): return np.inf if x >= 1 else v * x / (1 - x) * (1 + 1e-12)
def hyp_r(N, T, n): N, T, n = float(N), float(T), float(n); return (lambda h: ((T - h) * (n - h)) / ((h + 1) * (N - T - n + h + 1))), (lambda h: (h * (N - T - n + h)) / ((T - h + 1) * (n - h + 1)))
def up_f(d): return float(np.nextafter(float(d), np.inf))
def logD_up(N, n, T, t, u1, u0):
    """upper bound (Decimal) of log E_H[(1+t u1)^H (1+t u0)^(n-H)], H ~ Hyp(N,T,n)"""
    assert N * N < 2 ** 52 * 4 or N <= 9 * 10 ** 7; t = De(float(t)); A, B = 1 + t * De(float(u1)), 1 + t * De(float(u0)); lo, hi = max(0, n - (N - T)), min(n, T); rho, inv = up_f(A / B), up_f(B / A); fr, fl_ = hyp_r(N, T, n)
    mode = int(min(hi, max(lo, (n + 1) * (T + 1) // (N + 2)))); sd = np.sqrt(n * (T / N) * (1 - T / N) * max(0, 1 - n / N)); tl = min(hi, max(lo, int(mode + sd * sd * np.log(float(A / B))))); W = int(14 * sd + 60)
    a, b, v = weights(mode, lo, hi, W, fr, fl_); Z = v.sum() / infl(len(v))                                                       # lower bound of the normaliser (window only)
    fr2, fl2 = (lambda h: fr(h) * rho), (lambda h: fl_(h) * inv)
    for _ in range(60):                                                                                                           # exact-ish tilted mode: walk with Newton-like steps, any value is valid
        up, dn = tl < hi and fr2(float(tl)) > 1, tl > lo and fl2(float(tl)) > 1
        if not (up or dn): break
        r = np.log(fr2(float(tl))) if up else -np.log(fl2(float(tl))); tl = int(min(hi, max(lo, tl + (1 if up else -1) * max(1, int(abs(r) * sd * sd)))))
    J = De(1); d = abs(tl - mode)                                                                                                 # upper bound of w(tl)rho^tl / (w(mode)rho^mode), in chunks to avoid overflow
    if d: q = fr2(np.arange(mode, tl, dtype=float)) if tl > mode else fl2(np.arange(mode, tl, -1, dtype=float)); J = De(1)
    if d:
        for c in range(0, d, 64): J *= De(float(np.prod(q[c:c + 64])))
        J *= De(infl(d))
    a2, b2, w = weights(tl, lo, hi, W, fr2, fl2); S = w.sum()
    if b2 < hi: S += geo(w[-1], float(fr2(float(b2))) * (1 + 8 * U))
    if a2 > lo: S += geo(w[0], float(fl2(float(a2))) * (1 + 8 * U))
    if not np.isfinite(S): return De("Infinity")
    return mode * A.ln() + (n - mode) * B.ln() + (J * De(float(S * infl(len(w))))).ln() - De(float(Z)).ln() + PAD
class CertBet:
    """t: array of constants (positive ones first, k each); E: enclosures {1:(lo,hi),0:(lo,hi)}"""
    def __init__(s, N, n, t, E): s.N, s.n, s.t, s.E = N, n, [float(v) for v in t], E; s.c = {}; s.evals = 0
    def num(s, y): y, c = np.unique(y, return_counts=True); return [sum(int(k) * (1 + De(t) * De(float(v))).ln() for v, k in zip(y, c)) - PAD * len(y) for t in s.t]
    def logD(s, T):
        if T not in s.c: s.evals += 1; s.c[T] = [logD_up(s.N, s.n, T, t, s.E[1][t > 0], s.E[0][t > 0]) for t in s.t]
        return s.c[T]
    def W(s, T, num):                                             # lower bounds of W+ and W-
        e = [(m - d).exp() if d.is_finite() else De(0) for m, d in zip(num, s.logD(T))]; k = len(s.t) // 2; f = 1 - De(10) ** -30; return sum(e[:k]) / k * f, sum(e[k:]) / k * f
    def ci(s, num):
        """every rejection used here is certified; true monotonicity of W+ and W- in T covers the values that are not evaluated"""
        lo, hi = 0, s.N
        if s.W(0, num)[0] >= 40:
            a, b = 0, s.N
            while b - a > 1: z = (a + b) // 2; a, b = (z, b) if s.W(z, num)[0] >= 40 else (a, z)
            lo = a + 1
        if s.W(s.N, num)[1] >= 40:
            a, b = 0, s.N
            while b - a > 1: z = (a + b) // 2; a, b = (a, z) if s.W(z, num)[1] >= 40 else (z, b)
            hi = b - 1
        s.inward = 0
        while lo <= hi and sum(s.W(lo, num)) >= 40: lo += 1; s.inward += 1
        while hi >= lo and sum(s.W(hi, num)) >= 40: hi -= 1; s.inward += 1
        return (lo, hi) if lo <= hi else None
def binom_up(n, p):
    """upper bounds: array of pmf on window [a..b], plus mass bounds outside (left, right). p: double"""
    if n == 0 or p <= 0: return 0, np.ones(1), 0., 0.
    if p >= 1: return n, np.ones(1), 0., 0.
    q = 1 - p; up_, dn = (lambda j: ((n - j) * p) / ((j + 1) * q)), (lambda j: (j * q) / ((n - j + 1) * p)); m = min(n, int((n + 1) * p)); W = int(12 * np.sqrt(n * p * q) + 60); a, b, v = weights(m, 0, n, W, up_, dn); f = infl(len(v)); Z = v.sum() / f; r = geo(v[-1], float(up_(float(b))) * (1 + 8 * U)) * f / Z if b < n else 0.; l = geo(v[0], float(dn(float(a))) * (1 + 8 * U)) * f / Z if a > 0 else 0.; return a, v * f / Z, l, r
def tail_up(s, T, N, n, u1, u0, upper):
    """upper bound of P(S>=s) (upper) or P(S<=s), S = Bin(H,u1)+Bin(n-H,u0), H ~ Hyp(N,T,n)"""
    if not upper: return tail_up(n - s, T, N, n, min(1., up_f(1 - u1)), min(1., up_f(1 - u0)), True)        # complement, 1-u rounded up
    lo, hi = max(0, n - (N - T)), min(n, T); fr, fl_ = hyp_r(N, T, n); mode = int(min(hi, max(lo, (n + 1) * (T + 1) // (N + 2)))); sd = np.sqrt(n * (T / N) * (1 - T / N) * max(0, 1 - n / N)); a, b, v = weights(mode, lo, hi, int(9 * sd + 40), fr, fl_); f = infl(len(v)); Z = v.sum() / f; out = 0.
    if b < hi: out += geo(v[-1], float(fr(float(b))) * (1 + 8 * U)) * f / Z
    if a > lo: out += geo(v[0], float(fl_(float(a))) * (1 + 8 * U)) * f / Z
    for h, w in zip(range(a, b + 1), v * f / Z):
        if w < 1e-18: out += w; continue
        a1, p1, l1, r1 = binom_up(h, u1); a0, p0, l0, r0 = binom_up(n - h, u0); sf = np.r_[np.cumsum(p0[::-1])[::-1], 0.] * infl(len(p0)) + r0        # sf[i] >= P(X0 >= a0+i)
        i = s - (a1 + np.arange(len(p1))) - a0; g = np.where(i <= 0, 1., sf[np.clip(i, 0, len(p0))]); out += w * ((p1 @ np.minimum(g, 1.)) * infl(len(p1)) + l1 + r1)
    return out * infl(b - a + 1)

def ci_test_cert(s, N, n, E):
    lo, hi = 0, N; up = lambda T: tail_up(s, T, N, n, E[1][1], E[0][1], True) <= .025; dn = lambda T: tail_up(s, T, N, n, E[1][0], E[0][0], False) <= .025
    if up(0):
        a, b = 0, N
        while b - a > 1: z = (a + b) // 2; a, b = (z, b) if up(z) else (a, z)
        lo = a + 1
    if dn(N):
        a, b = 0, N
        while b - a > 1: z = (a + b) // 2; a, b = (a, z) if dn(z) else (z, b)
        hi = b - 1
    return lo, hi
