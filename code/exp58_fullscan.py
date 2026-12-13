"""exp49 again with the full-scan interval (every T tested, 2000 runs for width AND coverage), in one program, plus the
plan-only switch to 'resolve sampled items + exact hypergeometric interval'. Policies: cached plan designs (joy/sadness/surprise)."""
import sys, time
src = open("exp49_fpc.py").read(); exec(src[:src.index("for emo in (")])
from exp58_lib import Scan
t0 = time.time(); rows = []
for emo in ("anger", "disgust", "fear"):
    k = load(emo)[0]; pi = hist(k, 0); T = int(g[k].sum()); ct = SP.evaluate(curt[1], curt[2], g, pi)["cost"]
    for L in LS:
        j, wp, cp_ = pick[L]; nc = min(N, int(L / ct)); h = [hyp_ci(hypergeom.rvs(N, T, nc, random_state=RNG), nc) for _ in range(400)]
        r = {"query": q, "emo": emo, "truth": T, "L": L, "exact_db_labels": N * ct, "curt_hw": np.mean([(b - a) / 2 for a, b in h]), "curt_cov": np.mean([a <= T <= b for a, b in h]), "switch": bool(j is None or cp_ < wp)}
        if j is not None:
            c = C[j]; n = min(N, int(L / SP.evaluate(c[1], c[2], g, pi)["cost"])); out = {}
            fs = [setup(c, n, tr, z) for z in (True, False)]; on, lo, R = fs[0][1:]; u = np.unique((c[2][on] - lo) / R); SC = [Scan(f[0], u) for f in fs]
            lab, est, res = [], [], [[], []]; chk = 0.
            for b in range(2000):
                y, m = walk(k[RNG.permutation(N)[:n]], c[0], c[2]); z = (y - lo) / R; cc = SC[0].counts(z); lab.append(m.sum()); est.append(N * y.mean())
                if b < 3: chk = max(chk, *(abs(SC[0].W(cc)[t] - SC[0].F.logW(t, emp(z))) for t in (0, T, N // 2, N)))
                for i in (0, 1): res[i].append(SC[i].ci(cc))
            A = [np.array(x, float) for x in res]
            r |= {"n": n, "R": R, "labels": np.mean(lab), "rmse": np.sqrt(np.mean((np.array(est) - T) ** 2)), "check": chk}
            for nm, a in zip(("fpc", "mac"), A): r |= {f"cov_{nm}": np.mean((a[:, 0] <= T) & (T <= a[:, 1])), f"hw_{nm}": np.mean(a[:, 1] - a[:, 0]) / 2, f"gaps_{nm}": int((a[:, 2] == 0).sum())}
        rows.append(r)
    print("done", q, emo, round(time.time() - t0), "s", flush=True)
D = pd.DataFrame(rows); D.to_csv(RES / f"exp58_fullscan_{q}.csv", index=False); pd.set_option("display.width", 280); print(D.round(3).to_string(index=False))
