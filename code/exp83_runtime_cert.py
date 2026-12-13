"""Planning time vs panel size (one SOCP of the candidate grid, sparse flow matrix), interval time vs database size, per-item lookup.
Single process, CLARABEL default settings. Beta-binomial(1,4) planning distribution, majority."""
import time, resource, sys, numpy as np, pandas as pd, cvxpy as cp, scipy.sparse as ss
from scipy.special import gammaln
from scipy.stats import betabinom
from exp2_analyze import RES
from exp61_lib import Cert, lc, residual
M = int(sys.argv[1]); RNG = np.random.default_rng(1265); m = np.concatenate([np.full(i + 1, i) for i in range(M + 1)]); x = np.concatenate([np.arange(i + 1) for i in range(M + 1)]); S = len(m); ix = lambda i, j: i * (i + 1) // 2 + j; K = np.arange(M + 1)
t0 = time.process_time(); b1 = (m > 0) & (x > 0); b0 = (m > 0) & (x < m); F = ss.csr_matrix((np.r_[x[b1] / m[b1], (m - x)[b0] / m[b0]], (np.r_[np.where(b1)[0], np.where(b0)[0]], np.r_[ix(m[b1] - 1, x[b1] - 1), ix(m[b0] - 1, x[b0])])), shape=(S, S))
with np.errstate(all="ignore"): H = np.exp(np.where((K >= x[:, None]) & (M - K >= (m - x)[:, None]), lc(K[None], x[:, None]) + lc(M - K[None], (m - x)[:, None]) - lc(M, m[:, None]), -np.inf))
g = (K > M / 2) * 1.; pr = .98 * betabinom.pmf(K, M, 1, 4) + .02 / (M + 1); P = H @ pr; t, c, u = (cp.Variable(S, nonneg=True) for _ in range(3)); B = cp.Variable(S); r0 = np.zeros(S); r0[0] = 1; tb = time.process_time()
A, kap = 4., M / 6; prob = cp.Problem(cp.Minimize(P @ u), [t + c == r0 + F @ c, c[m == M] == 0, (P * m) @ t <= kap, H.T @ B == g, cp.SOC(t + u, cp.vstack([2 * B, t - u])), cp.abs(B) <= A * t]); prob.solve(solver="CLARABEL"); t1 = time.process_time()
print(dict(M=M, states=S, build_s=round(tb - t0, 2), solve_s=round(t1 - tb, 2), status=prob.status, peak_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)), flush=True)
if M == 36:
    ta, ca = np.maximum(t.value, 0), np.maximum(c.value, 0); r = ta + ca; s = np.where(r > 1e-9, ta / np.maximum(r, 1e-300), 1.); s = np.where(s < 1e-5, 0, np.where(s > 1 - 1e-5, 1, s)); s[m == M] = 1; a = np.where(ta > 1e-9, B.value / np.maximum(ta, 1e-300), 0.); on = ta > 1e-9; lo, R = a[on].min(), np.ptp(a[on]); z = time.process_time(); residual(m, x, s, a, g); print("residual certificate s", round(time.process_time() - z, 3))
    for N in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7):
        n = N // 10; k = RNG.choice(K, N, p=pr / pr.sum()); ks = k[:n]; xx = np.zeros(n, int); mm = np.zeros(n, int); live = np.ones(n, bool); z = time.process_time()
        while True:
            sid = mm * (mm + 1) // 2 + xx; live &= ~(RNG.random(n) < s[sid])
            if not live.any(): break
            y = RNG.random(n) < (ks - xx) / np.maximum(M - mm, 1); xx += live & y; mm += live
        t_acq = time.process_time() - z; y = np.clip((a[sid] - lo) / R, 0, 1); gv = (g @ pr) * (1 - g @ pr); from exp73_lib import enclose; from exp68_lib import tune; from cert_lib import CertBet; yt = np.where(on, np.clip((a - lo) / R, 0, 1), 0); EN = enclose(M, s, yt, g); p_ = (r * s * P)[on]; tp, tm, _, _ = tune(N, n, lo, R, 1.2 * gv, g @ pr, yt[on], p_ / p_.sum()); F = np.array([.5, 1, 2]); u = -tm / (1 + tm); z = time.process_time(); C = CertBet(N, n, np.r_[tp * F, -(u * F) / (1 + u * F)], EN); ci = C.ci(C.num(y)); t_ci = time.process_time() - z
        print(dict(N=N, n=n, T=int(g[k].sum()), ci=ci, interval_s=round(t_ci, 4), values_of_T=C.evals, inward=C.inward), flush=True)
