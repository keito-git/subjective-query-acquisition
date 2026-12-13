"""Checks of cert_lib against 60-digit evaluation (small and large N) and against scipy."""
import numpy as np, time
from decimal import Decimal as De, getcontext
from math import comb
from fractions import Fraction as Fr
from scipy.stats import binom, hypergeom
from cert_lib import *
getcontext().prec = 60; R = np.random.default_rng(1281); w = 0; bad = 0
for _ in range(300):
    N = int(R.integers(20, 2500)); n = int(R.integers(5, N + 1)); T = int(R.integers(0, N + 1)); t = float(R.choice([-.9, -.3, -.02, .01, .3, 3.])) * float(R.random()); u0 = float(R.random() * .3); u1 = u0 + float(R.random() * (1 - u0)); A, B = 1 + De(t) * De(u1), 1 + De(t) * De(u0)
    ex = (sum(De(comb(T, h) * comb(N - T, n - h)) * A ** h * B ** (n - h) for h in range(max(0, n - N + T), min(n, T) + 1)) / De(comb(N, n))).ln(); d = logD_up(N, n, T, t, u1, u0) - ex; bad += d < 0; w = max(w, float(d))
print("logD: violations", bad, "largest gap", w)
w = bad = 0
for _ in range(150):
    N = int(R.integers(20, 260)); n = int(R.integers(5, N + 1)); T = int(R.integers(0, N + 1)); u0 = float(R.random() * .2); u1 = u0 + float(R.random() * (1 - u0)); P0, P1 = Fr(u0), Fr(u1); s = int(R.integers(0, n + 1)); up = bool(R.integers(2)); getcontext().prec = 60; a, b = De(u1), De(u0); tot = De(0)
    for h in range(max(0, n - N + T), min(n, T) + 1):
        p1 = [De(comb(h, j)) * a ** j * (1 - a) ** (h - j) for j in range(h + 1)]; p0 = [De(comb(n - h, j)) * b ** j * (1 - b) ** (n - h - j) for j in range(n - h + 1)]; c = [De(0)]
        for x in p0: c.append(c[-1] + x)
        tot += De(comb(T, h) * comb(N - T, n - h)) / De(comb(N, n)) * sum(p * ((c[-1] - c[min(max(s - j, 0), n - h + 1)]) if up else c[min(max(s - j + 1, 0), n - h + 1)]) for j, p in enumerate(p1))
    u = tail_up(s, T, N, n, u1, u0, up); d = u - float(tot); bad += De(u) < tot; w = max(w, d)
print("tail: violations", bad, "largest gap", w)
for N in (10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7):
  for tt in (.3, -.3, .005): t0 = time.process_time(); v = logD_up(N, N // 10, N // 5, tt, .55, .05); t1 = time.process_time(); print(N, tt, "one logD_up", round(t1 - t0, 3), "s, minus exp65-style double:", float(v) - __import__("exp68_lib").logD(type("o", (), dict(N=N, n=N // 10, u1=.55, u0=.05, eta=0.))(), np.array([N // 5]), np.array([tt]))[0])
