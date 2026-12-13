"""Cache range-limited policies per query (planned on joy/sadness/surprise only), incl. the curtailed panel."""
import numpy as np, sys
from acq import queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC
import exp25_guarantee_reuse as G
G.KAP = np.geomspace(1.0, 24, 14); q = sys.argv[1]; g = queries(M)[q]; tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02)
D = [v for A in (1.5, 2.5, 4, 8) for v in G.ranged(g, tr, A)]
st = np.array([np.ptp(g[x:M - m + x + 1]) < 1e-12 for m, x in zip(SP.m, SP.x)], float); st[SP.m == M] = 1
fin = np.array([g[x] if np.ptp(g[x:M - m + x + 1]) < 1e-12 else 0. for m, x in zip(SP.m, SP.x)])
S = [d[0] for d in D] + [st]; T = [d[1] for d in D] + [SP.rho_tau(st)[1]]; A = [d[2][0] for d in D] + [fin]
np.savez(RES / f"exp47_designs_{q}.npz", stop=S, tau=T, a=A); print(q, len(S), "saved; last = curtailed")
