"""Plan-tuned bets. Same guarantee as exp61_lib (any t > -1 fixed before the data); t is chosen per side by the planned end point (pi0 only)."""
import numpy as np
from scipy.special import logsumexp
from exp61_lib import Cert, lc, AL
TH = np.log(2 / AL)
class CertT(Cert):
    def __init__(s, N, n, lo, R, tp, tm, eta=0.):
        s.N, s.n, s.eta = N, n, eta / R; s.u0, s.u1 = -lo / R, (1 - lo) / R; s.tp, s.tm = np.atleast_1d(tp), np.atleast_1d(tm); s.t = np.r_[s.tp, s.tm]; s.k = len(s.tp); s.cache = {}; s.calls = 0
    def logD(s, T):
        if T not in s.cache: s.calls += 1; s.cache[T] = logD(s, np.full(len(s.t), T), s.t)
        return s.cache[T]
def logD(s, T, t):
    """vectorised: one T per t"""
    out = np.empty(len(t))
    for T0 in np.unique(T):
        i = T == T0; H = np.arange(max(0, s.n - (s.N - T0)), min(s.n, T0) + 1); w = lc(T0, H) + lc(s.N - T0, s.n - H) - lc(s.N, s.n); k = w > w.max() - 700; b1, b0 = np.log(1 + t[i] * s.u1 + abs(t[i]) * s.eta), np.log(1 + t[i] * s.u0 + abs(t[i]) * s.eta)
        out[i] = logsumexp(w[k][None] + np.outer(b1, H[k]) + np.outer(b0, s.n - H[k]), axis=1)
    return out
def tune(N, n, lo, R, v0, p0, yv, yp, eta=0., C=np.geomspace(.35, 6, 9)):
    """yv, yp: normalised output values and probabilities under pi0. Returns best t>0, best t<0 and the planned ends."""
    s = CertT(N, n, lo, R, [1.], [-.5], eta); nu = s.u0 + p0 / R; l = C * np.sqrt(2 * TH / (n * max(v0 / R ** 2, 1e-9)))
    x = np.minimum(l * nu, .98); tp = np.unique(np.round(x / nu / (1 - x), 12)); y = np.minimum(l * (1 - nu), .98) / (1 - nu); tm = np.unique(np.round(-y / (1 + y * nu), 12)); R_ = []
    for t, sg in ((tp, 1), (tm, -1)):
        num = n * (np.log1p(np.outer(t, yv)) @ yp); a, b = np.zeros(len(t), int), np.full(len(t), N)
        while (b - a > 1).any():
            z = (a + b) // 2; rej = num - logD(s, z, t) >= TH; up = rej if sg > 0 else ~rej; a, b = np.where(up, z, a), np.where(up, b, z)
        i = np.argmin(a) if sg < 0 else np.argmax(b); R_.append((t[i], a[i] if sg < 0 else b[i]))
    (p, L), (m, U) = R_; return p, m, L, U
