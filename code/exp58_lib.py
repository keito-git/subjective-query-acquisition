"""Full-scan interval: all T = 0..N are tested; the interval is the hull of the accepted T (as in Algorithm 2).
For fixed (N, n, outputs, plan) everything except the counts of output values is precomputed, so a scan is one matrix product."""
import numpy as np
from scipy.special import logsumexp
from exp49_lib import FPC, AL
class Scan:
    def __init__(s, F, u):
        """F: FPC object; u: sorted unique scaled outputs."""
        s.F, s.u = F, u; L = [F.lams(T) for T in range(F.N + 1)]; s.mu = np.array([z[0] for z in L]); l = np.array([z[1] for z in L])
        s.D = np.array([F.logD(T, s.mu[T], l[T]) for T in range(F.N + 1)]); s.A = np.log1p(l[:, :, None] * (u[None, None] - s.mu[:, None, None])); s.k = l.shape[1]
    def W(s, c): return logsumexp(s.A @ c - s.D, axis=1) - np.log(s.k)
    def counts(s, y): return np.bincount(np.abs(y[:, None] - s.u[None]).argmin(1) if len(s.u) < 2 else np.clip(np.searchsorted((s.u[1:] + s.u[:-1]) / 2, y), 0, len(s.u) - 1), minlength=len(s.u)).astype(float)
    def ci(s, c): z = np.flatnonzero(s.W(c) < np.log(1 / AL)); return (z[0], z[-1], len(z) == z[-1] - z[0] + 1) if len(z) else (0, 0, True)
