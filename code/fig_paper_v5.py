"""Figures of the paper. Result panels read result CSVs only; Figures 1 and 2 use values of computed plans."""
import sys, glob, pathlib, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.ticker import FuncFormatter, FormatStrFormatter
RES = pathlib.Path(__file__).resolve().parents[1] / "results"; OUT = sys.argv[1]; WHICH = sys.argv[2].split(",") if len(sys.argv) > 2 else "12345"
NAVY, TEAL, ROSE, GREY, GOLD, SKY = "#0F4D92", "#4C9F9A", "#C8553D", "#8C8C8C", "#D9A441", "#A9C6E5"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 15, "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 1.2, "legend.frameon": False})
def save(f, n): f.savefig(f"{OUT}/{n}.pdf", bbox_inches="tight"); f.savefig(f"{OUT}/{n}.png", dpi=170, bbox_inches="tight"); plt.close(f)
QS = {"majority": ("Majority", NAVY, "o"), "agree75": ("Strong agreement", TEAL, "s"), "contested": ("Contested", GOLD, "^")}

def fig1():
    f = plt.figure(figsize=(14, 7)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 140); ax.set_ylim(0, 70); ax.axis("off")
    def box(x, y, w, h, fc, ec, ls="-", lw=1.3, r=1.0, z=1): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, ls=ls, lw=lw, zorder=z))
    def arr(a, b, c="black", lw=1.8, ls="-", st="arc3", z=4): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=c, lw=lw, ls=ls, connectionstyle=st, zorder=z))
    def tx(x, y, s, **k): ax.text(x, y, s, va="center", zorder=5, **k)
    # (a),(b): the same two items under two procedures
    Y = [1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]; B = [0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    for ox, title, ec, fc, cut, out in ((2, "(a) Predicate resolution: ask until the majority is decided", GREY, "#F5F5F5", (22, 20), ("1", "0")), (71, "(b) Proposed: stop early and output a correction value", NAVY, "#EAF1F9", (4, 1), ("1.81", "−0.07"))):
        box(ox, 41, 67, 27, fc, ec, lw=1.6); tx(ox + 2, 65, title, weight="bold", fontsize=14, color="black" if ec == GREY else NAVY)
        for r, (seq, n, o) in enumerate(zip((Y, B), cut, out)):
            y = 57.5 - 9.5 * r; tx(ox + 2, y, f"Item {'AB'[r]}", fontsize=13)
            for j in range(36):
                asked = j < n; c = (ROSE if seq[j] else SKY) if asked else "white"; ax.add_patch(Circle((ox + 10.2 + (j % 18) * 2.15, y + 1.35 - 2.7 * (j // 18)), .88, fc=c, ec="#6B6B6B" if asked else "#CFCFCF", lw=.8, zorder=3))
            arr((ox + 49.6, y), (ox + 54, y)); box(ox + 54.6, y - 2.4, 10.6, 4.8, "white", ec, lw=1.6, z=3); tx(ox + 59.9, y, o, ha="center", fontsize=15, weight="bold", color="black" if ec == GREY else NAVY); tx(ox + 29.5, y - 4.1, f"{n} judgment{'s' * (n > 1)} asked", ha="center", fontsize=12, color="#444444")
    tx(130.9, 62, "output", ha="center", fontsize=11.5, color="#444444"); tx(61.9, 62, "output", ha="center", fontsize=11.5, color="#444444")
    for x, c, l in ((50, ROSE, "positive"), (64, SKY, "negative"), (78, "white", "not asked")): ax.add_patch(Circle((x, 38.4), .88, fc=c, ec="#6B6B6B", lw=.8)); tx(x + 1.7, 38.4, l, fontsize=12)
    # (c): the pipeline with two separated paths
    box(2, 15.5, 136, 19.5, "#EEF6F5", TEAL, lw=1.8); tx(4, 32.6, "(c) Validity path: does not use planning statistics", weight="bold", fontsize=14, color="#2F7772")
    S = [(4.5, 24, "Query semantics", "function $g$, panel size $M$"), (38, 30, "Panel-wise unbiasedness", r"$E[a\,|\,K]=g(K)$ for every $K$"), (77, 24, "Judgment acquisition", "stop and output $a(s)$"), (110, 26, "Finite-database inference", "95% interval for $T$")]
    for x, w, t, s in S: box(x, 18, w, 10.6, "white", TEAL, lw=1.4, z=2); tx(x + w / 2, 25.3, t, ha="center", weight="bold", fontsize=13); tx(x + w / 2, 21, s, ha="center", fontsize=12.5)
    for (x, w, *_), (x2, *_) in zip(S, S[1:]): arr((x + w + .3, 23.3), (x2 - .4, 23.3))
    box(2, 1.5, 136, 10.5, "#FBEFEC", ROSE, ls="--", lw=1.6); tx(4, 9.6, "Efficiency path", weight="bold", fontsize=14, color=ROSE)
    box(27, 2.6, 33, 6.4, "white", ROSE, z=2); tx(43.5, 5.8, r"Planning distribution $\pi_0$ (may be wrong)", ha="center", fontsize=12.5); box(72, 2.6, 34, 6.4, "white", ROSE, z=2); tx(89, 5.8, "Choice of the stopping rule and outputs", ha="center", fontsize=12.5); arr((60.3, 5.8), (71.6, 5.8), ROSE)
    arr((89, 9.2), (89, 17.6), ROSE, 2.2); tx(90.5, 13.7, "cost and width only", fontsize=12.5, color=ROSE, style="italic"); arr((53, 17.8), (75, 9.2), TEAL, 1.8); tx(49.5, 13.7, "constraint", fontsize=12.5, color="#2F7772", style="italic"); save(f, "fig1_overview_v3")

def fig2():
    Z = np.load(RES / "fig2_plan.npz"); M = 12; m, x, s, a, t, ok = (Z[k] for k in ("m", "x", "s", "a", "t", "ok")); st = ok & (t > 1e-7); dec = (x >= 7) | (m - x >= 6); f, ax = plt.subplots(figsize=(8.2, 5)); lim = 2.4; cm = plt.cm.RdBu_r; nm = matplotlib.colors.TwoSlopeNorm(1, -.4, 2.4); BL = plt.cm.Blues
    r = ~ok; ax.scatter(m[r], x[r], s=22, fc="#EDEDED", ec="none", label="Not reached"); c = ok & ~st; ax.scatter(m[c], x[c], s=230, fc="white", ec="#777777", lw=1, label="Always continue")
    for sel, mk, l in ((st & ~dec, "o", "Stop before the majority is decided"), (st & dec, "s", "Stop after the majority is decided")): z = ax.scatter(m[sel], x[sel], s=430, marker=mk, c=np.clip(a[sel], 0, None), cmap=BL, vmin=-.3, vmax=3.2, ec=NAVY if mk == "o" else "black", lw=2.2 if mk == "o" else 1, label=l, zorder=3)
    pt = st & (s < 1 - 1e-6); print("stop probabilities below 1:", [(int(m[i]), int(x[i]), round(float(s[i]), 3)) for i in np.where(pt)[0]]); ax.scatter(m[pt], x[pt], s=640, fc="none", ec=ROSE, ls="--", lw=1.5, zorder=2, label="Stop with probability below 1")
    for i in np.where(st)[0]: ax.text(m[i], x[i], f"{a[i] + 0.:.1f}".replace("-0.0", "0.0").replace("-", "−"), ha="center", va="center", fontsize=11.5, color="white" if a[i] > 1.55 else "black", zorder=4)
    ax.plot([0, 12.4], [0, 6.2], c=ROSE, ls="--", lw=1.3); ax.text(12.5, 6.25, "half", color=ROSE, va="center", fontsize=12); ax.set(xlabel="Judgments asked $m$", ylabel="Positive judgments $x$", xlim=(-.8, 13.3), ylim=(-.8, 12.6)); ax.set_xticks(range(0, 13, 2)); ax.set_yticks(range(0, 13, 2))
    h, l = ax.get_legend_handles_labels(); L = ax.legend(h, l, loc="upper left", fontsize=12, handletextpad=.5, labelspacing=.75)
    for q in L.legend_handles: q.set_sizes([90 if len(q.get_sizes()) and q.get_sizes()[0] > 30 else 22])
    save(f, "fig2_policy_v4")

def fig3():
    D = pd.read_csv(RES / "exp57_error_table.csv"); D = D[(D["query"] == "majority") & (D.subset == "all")]; V = pd.read_csv(RES / "exp63_persona_majority.csv"); Ls = [600, 2400, 9600, 38400]; f, ax = plt.subplots(2, 3, figsize=(14, 5.3), sharex="col")
    S = {"resolve every sampled item": ("Resolve sampled items", GREY, "s", "--"), "Lee-Valiant Sec.7 type": ("Plan-dependent joint optimization", ROSE, "^", "-."), "ours": ("Proposed", NAVY, "o", "-")}; fm = FuncFormatter(lambda v, _: f"{v:,.0f}")
    for i, e in enumerate(("anger", "disgust", "fear")):
        for k, (l, c, mk, ls) in S.items(): ax[0, i].plot(Ls, D[(D.emo == e) & (D.method == k)][[f"rmse{L}" for L in Ls]].to_numpy().ravel(), color=c, marker=mk, ls=ls, lw=2.4, ms=7, label=l)
        ax[0, i].set(xscale="log", yscale="log", ylim=(3, 150)); ax[0, i].set_title(f"({'abc'[i]}) {e.capitalize()}: error"); ax[0, i].set_yticks([3, 10, 30, 100]); ax[0, i].yaxis.set_major_formatter(fm); ax[0, i].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        for k, n in (("plan", "Lee-Valiant Sec.7 type"), ("ours", "ours")): d = V[(V.target == e) & (V.method == k)]; _, c, mk, ls = S[n]; ax[1, i].plot(d.L, 100 * d.cov_truth, color=c, marker=mk, ls=ls, lw=2.4, ms=7)
        ax[1, i].axhline(95, c="black", ls=":", lw=1.6); ax[1, i].set(xscale="log", ylim=(0, 107), xlabel="Judgments"); ax[1, i].set_title(f"({'def'[i]}) {e.capitalize()}: coverage"); ax[1, i].set_xticks(Ls); ax[1, i].xaxis.set_major_formatter(fm); ax[1, i].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[1, 0].text(620, 80, "95% target", fontsize=14); ax[0, 0].set_ylabel("RMSE (items)"); ax[1, 0].set_ylabel("Coverage (%)"); f.tight_layout(w_pad=1.5, h_pad=1.2); h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.08)); save(f, "fig3_misspecification_v3")

def fig4():
    f, ax = plt.subplots(1, 4, figsize=(14, 3.7), sharey=True)
    for i, (d, t) in enumerate((("persona", "Persona-E$^2$"), ("chaosnli", "ChaosNLI"), ("dices", "DICES"), ("cifar", "CIFAR-10H"))):
        A = []
        for q, (l, c, mk) in QS.items():
            p = RES / f"exp76_{d}_{q}.csv"
            if not p.exists(): continue
            D = pd.read_csv(p); y = np.where(D.choice == "resolve", 1, D.ratio); FR = np.tile([2, 5, 10, 20, 40], len(D) // 5 + 1)[:len(D)]
            x = FR if d != "persona" else 100 * D.L / (D.N * D["exact_item"]) if "exact_item" in D else D.target.map({"anger": 66848 if q == "majority" else 0}).fillna(0)
            if d == "persona": T = pd.read_csv(RES / f"exp58_fullscan_{q}.csv").groupby("emo").exact_db_labels.first(); x = 100 * D.L / D.target.map(T)
            new = q == "agree75" and d in ("dices", "cifar"); ax[i].scatter(x, y, fc="none" if new else c, ec=c, marker=mk, s=44, alpha=.85, lw=1.5 if new else 0, label=l + (" (held out)" if new else "")); A.append(y)
        A = np.concatenate(A); print(d, len(A), "narrower", (A < .9995).sum(), "equal", (abs(A - 1) <= .0005).sum(), "wider", (A > 1.0005).sum(), "median", np.median(A), "max", A.max()); ax[i].text(.04, .05, f"narrower: {(A < .9995).sum()}/{len(A)}\nmedian ratio: {np.median(A):.2f}", transform=ax[i].transAxes, fontsize=14)
        ax[i].axhline(1, c="black", ls=":", lw=1.6); ax[i].set(xscale="log", xlabel="Budget (% of full resolution)", ylim=(-.25, 1.25)); ax[i].set_yticks([0, .25, .5, .75, 1]); ax[i].set_title(f"({'abcd'[i]}) {t}"); ax[i].set_xticks([1, 10, 100] if d == "persona" else [2, 5, 10, 20, 40]); ax[i].xaxis.set_major_formatter(FormatStrFormatter("%g")); ax[i].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[0].set_ylabel("Interval width ratio"); f.tight_layout(w_pad=1); Hd = {l: h for a in ax for h, l in zip(*a.get_legend_handles_labels())}; f.legend(Hd.values(), Hd.keys(), loc="lower center", ncol=4, bbox_to_anchor=(.5, -.12)); save(f, "fig4_width_v3")

def fig5():
    D = pd.read_csv(RES / "exp64b_price_bound_norm.csv"); f, ax = plt.subplots(1, 2, figsize=(7.4, 3.5))
    for q, (l, c, mk) in QS.items(): d = D[D["query"] == q]; ax[0].scatter(d.U, d.PoR, color=c, marker=mk, s=46, alpha=.85, lw=0, label=l); ax[1].scatter(d.bound, d.PoR, color=c, marker=mk, s=46, alpha=.85, lw=0)
    ax[0].set(xscale="log", xlabel="Normalized squared bias $U$", ylabel="Price of robustness"); ax[0].legend(loc="upper left", fontsize=12, handletextpad=.1, borderaxespad=.1); ax[0].set_title("(a) Squared bias"); v = [1, 10.5]; ax[1].plot(v, v, c="black", ls=":", lw=1.6); ax[1].text(3.05, 2.95, "price = bound", fontsize=12.5, va="center"); ax[1].set(xscale="log", xlabel="Upper bound on the price", ylabel="Price of robustness", ylim=(.9, 3.1), xlim=(.97, 11)); ax[1].set_xticks([1, 2, 5, 10]); ax[1].xaxis.set_major_formatter(FormatStrFormatter("%g")); ax[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax[1].set_title("(b) Upper bound"); f.tight_layout(w_pad=2); save(f, "fig5_price_v5")
for w in WHICH: globals()["fig" + w]()
