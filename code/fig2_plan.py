"""Compute the small example plan drawn in Figure 2 (M=12, majority, Beta-binomial(1,4) planning prior)."""
import numpy as np
from exp2_analyze import RES
from acq import Space, optimize, queries
from scipy.stats import betabinom
M = 12; sp = Space(M); g = queries(M)["majority"]; pr = .98 * betabinom.pmf(np.arange(M + 1), M, 1, 4) + .02 / (M + 1); o = optimize(sp, g, pr, kappas=np.geomspace(.5, 12, 14))[0]; stop, a = o[1], o[3]; t = o[2]
c = np.maximum(t, 0); reach = np.zeros(len(sp.m)); reach[0] = 1
# reach coefficient by forward recursion: rho_s = tau_s + c_s
for i in range(1, len(sp.m)):
    m, x = sp.m[i], sp.x[i]; r = 0
    if x <= m - 1: j = (m - 1) * m // 2 + x; r += (reach[j] - t[j]) * (m - x) / m
    if x >= 1: j = (m - 1) * m // 2 + x - 1; r += (reach[j] - t[j]) * x / m
    reach[i] = max(r, 0)
ok = reach > 1e-7; s = np.clip(t / np.maximum(reach, 1e-30), 0, 1)
print("max output", a[t > 1e-7].max(), a[t > 1e-7].min(), "unbiased err", np.abs(sp.H.T @ (t * a) - g).max())
np.savez(RES / "fig2_plan.npz", m=sp.m, x=sp.x, s=s, a=a, t=t, ok=ok)
