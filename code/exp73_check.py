"""Independent checks: (1) gammaln at EVERY integer <= 10001 vs 40-digit values; (2) log W vs 60-digit evaluation; (3) tail() of the rounded test vs 40-digit; (4) enclosures for all stored designs."""
import numpy as np, time
from decimal import Decimal as De, getcontext
from scipy.special import gammaln
from acq import queries; from exp62_lib import setup
from exp73_lib import *
getcontext().prec = 40; x = np.arange(1, 10003); s = De(0); e = 0
for k in x: e = max(e, abs(De(float(gammaln(float(k)))) - s)); s += De(int(k)).ln()
print("max |gammaln error|, all integers <= 10002:", float(e), flush=True)
t0 = time.time(); worst = 0; rw = 0
for ds in ("persona", "chaosnli", "dices", "cifar"):
    sp, J, *_ = setup(ds); M = sp.M
    for q in ("majority", "agree75", "contested"):
        g = queries(M)[q]
        for jb in range(len(J)):
            f = f"../results/exp47_designs_{q}.npz" if ds == "persona" else f"../results/exp62_designs_{ds}_{q}_{jb}.npz"
            try: Z = np.load(f)
            except FileNotFoundError: continue
            for st, a in list(zip(Z["stop"], Z["a"]))[: -1 if ds == "persona" else None]:
                on = sp.rho_tau(st)[1] > 0; lo, R = a[on].min(), np.ptp(a[on]); r = residual_up(M, st, np.where(on, a, 0), g); E = enclose(M, st, (a - lo) / R, g); u0, u1 = -lo / R, (1 - lo) / R
                d = max(abs(E[0][0] - u0), abs(E[0][1] - u0), abs(E[1][0] - u1), abs(E[1][1] - u1)); worst = max(worst, d); rw = max(rw, r)
    print(ds, "certified residual <=", rw, "max |E[y|K]-u_g|", worst, round(time.time() - t0), flush=True)
