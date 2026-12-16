"""Paper figures v6 (PVLDB English version). Result panels read result CSVs only; Figures 1 and 2 use values of computed plans.
Style references: figures4papers (ImmunoStruct box plots with points, Dispersion panels: thick axes, fixed semantic colours,
legend outside the data area) and topconf-paper-figure-gallery / lab reference folder (framed stages with bold (a)-(e) titles,
math-labelled nodes, grey block arrows). All text in Times New Roman.
Usage: python3 fig_paper_v6.py <outdir> 1,2,3,4,5"""
import sys, pathlib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon
from matplotlib.ticker import FuncFormatter, FormatStrFormatter, NullLocator
from scipy.stats import spearmanr

RES = pathlib.Path(__file__).resolve().parents[1] / "results"
OUT = sys.argv[1]
WHICH = sys.argv[2].split(",") if len(sys.argv) > 2 else list("12345")
NAVY, TEAL, ROSE, GREY, GOLD, SKY = "#0F4D92", "#3E8E89", "#C8553D", "#8C8C8C", "#D9A441", "#A9C6E5"
INK = "#222222"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": 14, "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 1.5,
    "xtick.major.width": 1.3, "ytick.major.width": 1.3, "xtick.major.size": 5, "ytick.major.size": 5,
    "legend.frameon": False, "axes.titlesize": 15, "axes.labelsize": 14.5})


def save(f, n):
    f.savefig(f"{OUT}/{n}.pdf", bbox_inches="tight")
    f.savefig(f"{OUT}/{n}.png", dpi=200, bbox_inches="tight")
    plt.close(f)


QS = {"majority": ("Majority", NAVY, "o"), "agree75": ("Strong agreement", TEAL, "s"), "contested": ("Contested", GOLD, "^")}


def load_plan():
    Z = np.load(RES / "fig2_plan.npz")
    return (Z[k] for k in ("m", "x", "s", "a", "t", "ok"))


# ----------------------------------------------------------------------------------------------------------------
def fig1():
    W, H = 140, 70
    f = plt.figure(figsize=(11.2, 11.2 * H / W))
    ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def box(x, y, w, h, fc="white", ec=GREY, ls="-", lw=1.3, r=0.8, z=1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, ls=ls, lw=lw, zorder=z))

    def arr(a, b, c=INK, lw=1.6, ls="-", z=4, ms=14):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls, zorder=z, shrinkA=0, shrinkB=0))

    def block_arrow(x, y, w=3.2, h=3.0):  # grey block arrow pointing right
        ax.add_patch(Polygon([(x, y - h * .32), (x + w * .55, y - h * .32), (x + w * .55, y - h * .6), (x + w, y),
                              (x + w * .55, y + h * .6), (x + w * .55, y + h * .32), (x, y + h * .32)],
                             closed=True, fc="#D5D5D5", ec="#9A9A9A", lw=1, zorder=3))

    def tx(x, y, s, **k):
        k.setdefault("va", "center"); k.setdefault("color", INK)
        ax.text(x, y, s, zorder=6, **k)

    def title(x, y, lab, s, c=INK):
        tx(x, y, lab, weight="bold", fontsize=14.5, color=c); tx(x + 3.6, y, s, weight="bold", fontsize=14.5, color=c)

    def axes2(x0, y0, w, h):
        ax.annotate("", xy=(x0 + w, y0), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1))
        ax.annotate("", xy=(x0, y0 + h), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1))

    # ---- top row: the same two items under two procedures (computed plan, M = 36, majority) ----
    Y = [1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]
    B = [0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    top = 44
    for ox, lab, ttl, ec, fc, cut, out, oc in (
            (1, "(a)", "Predicate resolution", GREY, "#F6F6F6", (22, 20), ("1", "0"), INK),
            (71, "(b)", "Robust early stopping (proposed)", NAVY, "#EEF3FA", (4, 1), ("1.81", "−0.07"), NAVY)):
        box(ox, top, 68, 24.5, fc, ec, lw=1.6)
        title(ox + 1.8, top + 22.0, lab, ttl, ec if ec == NAVY else INK)
        tx(ox + 60.4, top + 18.6, "output", ha="center", fontsize=12, color="#555555")
        for r, (seq, n, o) in enumerate(zip((Y, B), cut, out)):
            y = top + 14.2 - 8.8 * r
            tx(ox + 1.8, y, f"item {'AB'[r]}", fontsize=13)
            for j in range(36):
                asked = j < n
                c = (ROSE if seq[j] else SKY) if asked else "white"
                ax.add_patch(Circle((ox + 10.6 + (j % 18) * 2.12, y + 1.3 - 2.6 * (j // 18)), .82, fc=c,
                                    ec="#5E5E5E" if asked else "#CCCCCC", lw=.8, zorder=3))
            if ec == NAVY:  # stopping point
                xs = ox + 10.6 + (n - 1) * 2.12 + 1.06
                ax.plot([xs, xs], [y - 2.7, y + 2.7], color=NAVY, lw=1.6, zorder=4)
                tx(xs + .5, y + 3.4, "stop", fontsize=11, color=NAVY, style="italic")
            arr((ox + 49.4, y), (ox + 54.2, y))
            box(ox + 55.0, y - 2.3, 10.8, 4.6, "white", ec, lw=1.6, z=3)
            tx(ox + 60.4, y, o, ha="center", fontsize=15, weight="bold", color=oc)
            tx(ox + 29.6, y - 3.9, f"{n} judgment{'s' * (n > 1)}", ha="center", fontsize=12, color="#555555")
    for x, c, l in ((53, ROSE, "yes"), (63, SKY, "no"), (72, "white", "not asked")):
        ax.add_patch(Circle((x, top - 2.3), .82, fc=c, ec="#5E5E5E", lw=.8)); tx(x + 1.6, top - 2.3, l, fontsize=12.5)

    # ---- bottom row: planning -> acquisition -> inference ----
    by, bh = 1.0, 38.0
    # (c) planning
    box(1, by, 45, bh, "white", GREY, lw=1.6)
    title(2.8, by + bh - 2.7, "(c)", "Planning")
    ax.add_patch(Circle((6.6, 26.5), 2.6, fc="#F3F7F7", ec=TEAL, lw=1.5, zorder=3)); tx(6.6, 26.5, r"$g,M$", ha="center", fontsize=13.5)
    ax.add_patch(Circle((6.6, 14.0), 2.6, fc="#FBF0ED", ec=ROSE, lw=1.5, zorder=3)); tx(6.6, 14.0, r"$\pi_0$", ha="center", fontsize=15)
    tx(6.6, 22.7, "query", ha="center", fontsize=11.5, color="#555555")
    tx(6.9, 10.3, "may be wrong", ha="center", fontsize=10.5, color=ROSE, style="italic")
    box(12.2, 10.5, 15.0, 20.0, "white", INK, lw=1.4, z=2)
    tx(19.7, 28.4, "convex", ha="center", fontsize=12.5, weight="bold"); tx(19.7, 26.0, "program", ha="center", fontsize=12.5, weight="bold")
    tx(19.7, 22.4, r"$\min\ E_{\pi_0}[a^2]$", ha="center", fontsize=12.2); tx(19.7, 19.8, r"$+\,\mu E_{\pi_0}[m]$", ha="center", fontsize=12.2)
    tx(19.7, 16.6, "s.t.", ha="center", fontsize=11.5, color="#555555"); tx(19.7, 13.6, r"$E[a\,|\,K]=g(K)$", ha="center", fontsize=11.5, color=TEAL)
    arr((9.3, 25.4), (12.1, 23.8), TEAL, 1.6); arr((9.3, 15.1), (12.1, 16.8), ROSE, 1.6, ls="--")
    m, x, s, a, t, ok = load_plan(); st = ok & (t > 1e-7)
    ox, oy, sx, sy = 32.4, 11.2, 0.95, 1.36
    for i in range(len(m)):
        if not ok[i]: continue
        c = ("#E8F0F8" if a[i] < .5 else "#4F86C0") if st[i] else "white"
        ax.add_patch(Circle((ox + sx * m[i], oy + sy * x[i]), .48, fc=c, ec=NAVY if st[i] else "#A8A8A8", lw=1.2 if st[i] else .9, zorder=3))
    axes2(ox - .9, oy - 1.2, sx * 13.4, sy * 13.4)
    tx(ox + sx * 11.6, oy - 2.6, r"$m$", ha="center", fontsize=12.5); tx(ox - 2.2, oy + sy * 12.6, r"$x$", ha="center", fontsize=12.5)
    tx(ox + 4.4, oy + sy * 15.6, r"policy $\tau$, outputs $a(s)$", ha="center", fontsize=11.5)
    arr((27.4, 20.0), (30.6, 20.0), INK, 1.4)
    ax.plot([2.8, 6.0], [5.4, 5.4], color=TEAL, lw=1.8); tx(6.6, 5.4, "validity: fixed by $g$ and $M$", fontsize=11.5, color=TEAL)
    ax.plot([2.8, 6.0], [3.0, 3.0], color=ROSE, lw=1.8, ls="--"); tx(6.6, 3.0, "efficiency: cost and width only", fontsize=11.5, color=ROSE)
    block_arrow(46.6, by + bh / 2)

    # (d) acquisition
    box(50.5, by, 38, bh, "white", GREY, lw=1.6)
    title(52.3, by + bh - 2.7, "(d)", "Acquisition")
    tx(69.5, 31.3, r"$n$ of $N$ items, sampled without replacement", ha="center", fontsize=11.5, color="#555555")
    rows = [((1, 1, 1, 1), 4), ((0,), 1), ((1, 1, 0, 1, 1, 0, 1), 7)]
    for r, (seq, n) in enumerate(rows):
        y = 26.0 - 6.0 * r
        tx(52.6, y, rf"$i={r + 1}$", fontsize=12.5)
        for j in range(8):
            asked = j < n
            ax.add_patch(Circle((58.3 + j * 1.75, y), .68, fc=(ROSE if seq[j] else SKY) if asked else "white",
                                ec="#5E5E5E" if asked else "#CCCCCC", lw=.8, zorder=3))
        arr((72.6, y), (74.6, y), INK, 1.2, ms=11)
        tx(75.2, y, rf"$a(s_{r + 1})$", fontsize=12.5)
        arr((80.9, y), (82.5, y), "#777777", 1.0, ms=10)
        tx(83.0, y, rf"$Y_{r + 1}$", fontsize=12.5, color=NAVY)
    tx(69.5, 9.6, r"$Y_i$: output rescaled to $[0,1]$", ha="center", fontsize=12, color="#555555")
    ax.plot([53, 86], [7.4, 7.4], color="#DDDDDD", lw=1, zorder=2)
    tx(69.5, 4.6, r"$E[Y_i\,|\,K_i]=u_1$ if $g(K_i)=1$, else $u_0$", ha="center", fontsize=12.2, color=TEAL)
    block_arrow(89.1, by + bh / 2)

    # (e) inference: schematic test statistic (shape only, no ticks)
    box(93, by, 46, bh, "white", GREY, lw=1.6)
    title(94.8, by + bh - 2.7, "(e)", "Finite-database inference")
    tx(116, 31.3, r"$H\sim\mathrm{Hyp}(N,T,n)$, so $D_t$ depends only on $T$", ha="center", fontsize=11.8, color="#555555")
    px0, py0, pw, ph = 98.5, 10.5, 35, 14.5
    T = np.linspace(0, 1, 300); Wc = 0.22 + 2.2 * (T - .47) ** 2 * (1 + .1 * (T > .47))
    ax.plot(px0 + pw * T, py0 + ph * Wc, color=NAVY, lw=2.0, zorder=4)
    thr = 0.55
    ax.plot([px0, px0 + pw], [py0 + ph * thr] * 2, color=ROSE, ls="--", lw=1.4, zorder=3)
    tx(px0 + pw + .5, py0 + ph * thr, r"$20$", fontsize=12.5, color=ROSE)
    inside = Wc < thr; lo, hi = T[inside].min(), T[inside].max()
    ax.add_patch(Rectangle((px0 + pw * lo, py0), pw * (hi - lo), ph * thr, fc="#DCE8F4", ec="none", zorder=2))
    axes2(px0 - .6, py0, pw + 2.0, ph + 2.6)
    tx(px0 + pw + 2.0, py0 - 1.6, r"$T$", fontsize=13)
    tx(px0 + .8, py0 + ph + 2.4, r"$W(T)$", fontsize=13, color=NAVY)
    xl, xh = px0 + pw * lo, px0 + pw * hi
    ax.plot([xl, xl], [py0 - 1.6, py0 - .2], color=NAVY, lw=1.6); ax.plot([xh, xh], [py0 - 1.6, py0 - .2], color=NAVY, lw=1.6)
    ax.plot([xl, xh], [py0 - .9] * 2, color=NAVY, lw=1.6)
    tx((xl + xh) / 2, py0 - 3.7, r"95% interval for $T$", ha="center", fontsize=12.5, color=NAVY)
    tx((xl + xh) / 2, py0 + ph * thr * .22, "not rejected", ha="center", fontsize=11.5, color=NAVY, style="italic")
    save(f, "fig1_overview_v6")


# ----------------------------------------------------------------------------------------------------------------
def fig2():
    m, x, s, a, t, ok = load_plan(); M = 12
    st = ok & (t > 1e-7); dec = (x >= 7) | (m - x >= 6)
    f, ax = plt.subplots(figsize=(5.9, 3.3))
    # shade states where the majority is already decided
    for i in range(len(m)):
        if ok[i] and dec[i]:
            ax.add_patch(Rectangle((m[i] - .5, x[i] - .5), 1, 1, fc="#F1F1F1", ec="none", zorder=0))
    r = ~ok
    ax.scatter(m[r], x[r], s=10, fc="#E3E3E3", ec="none", zorder=1)
    c = ok & ~st
    ax.scatter(m[c], x[c], s=150, fc="white", ec="#8A8A8A", lw=1.0, zorder=2)
    cmap = plt.cm.Blues; nm = matplotlib.colors.Normalize(-.4, 2.6)
    early = st & ~dec
    for sel, mk, lw, ec in ((early, "o", 2.2, NAVY), (st & dec, "s", 1.0, INK)):
        ax.scatter(m[sel], x[sel], s=300, marker=mk, c=np.clip(a[sel], 0, None), cmap=cmap, norm=nm, ec=ec, lw=lw, zorder=3)
    pt = st & (s < 1 - 1e-6)
    ax.scatter(m[pt], x[pt], s=520, fc="none", ec=ROSE, ls=(0, (2.2, 1.6)), lw=1.5, zorder=2)
    for i in np.where(st)[0]:
        v = f"{a[i] + 0.:.1f}".replace("-0.0", "0.0").replace("-", "−")
        ax.text(m[i], x[i], v, ha="center", va="center", fontsize=10.5, color="white" if a[i] > 1.55 else INK, zorder=4)
    ax.plot([0, 12.4], [0, 6.2], c=ROSE, ls="--", lw=1.2, zorder=1); ax.text(12.55, 6.2, r"$x=m/2$", color=ROSE, va="center", fontsize=12)
    ax.set(xlabel=r"Judgments asked $m$", ylabel=r"Yes answers $x$", xlim=(-.7, 13.6), ylim=(-.7, 12.7))
    ax.set_xticks(range(0, 13, 2)); ax.set_yticks(range(0, 13, 2))
    H = [plt.Line2D([], [], ls="", marker="o", ms=10, mfc="white", mec="#8A8A8A", label="continue"),
         plt.Line2D([], [], ls="", marker="o", ms=10, mfc=cmap(.35), mec=NAVY, mew=2.2, label="stop before majority is decided"),
         plt.Line2D([], [], ls="", marker="s", ms=10, mfc=cmap(.35), mec=INK, label="stop after majority is decided"),
         plt.Line2D([], [], ls="", marker="o", ms=13, mfc="none", mec=ROSE, mew=1.5, label="stop with probability below 1"),
         Rectangle((0, 0), 1, 1, fc="#F1F1F1", label="majority decided")]
    ax.legend(handles=H, loc="upper center", bbox_to_anchor=(.47, -.15), ncol=2, fontsize=12, handletextpad=.4, columnspacing=1.0, labelspacing=.6)
    save(f, "fig2_policy_v6")


# ----------------------------------------------------------------------------------------------------------------
def fig3():
    D = pd.read_csv(RES / "exp57_error_table.csv"); D = D[(D["query"] == "majority") & (D.subset == "all")]
    V = pd.read_csv(RES / "exp63_persona_majority.csv"); Ls = [600, 2400, 9600, 38400]
    f, ax = plt.subplots(2, 3, figsize=(11, 4.6), sharex="col")
    S = {"resolve every sampled item": ("Predicate resolution (sampled items)", GREY, "s", "--"),
         "Lee-Valiant Sec.7 type": ("Plan-dependent joint optimization", ROSE, "^", "-."),
         "ours": ("Proposed", NAVY, "o", "-")}
    fm = FuncFormatter(lambda v, _: f"{v:,.0f}")
    for i, e in enumerate(("anger", "disgust", "fear")):
        A = ax[0, i]
        for k, (l, c, mk, ls) in S.items():
            y = D[(D.emo == e) & (D.method == k)][[f"rmse{L}" for L in Ls]].to_numpy().ravel()
            A.plot(Ls, y, color=c, marker=mk, ls=ls, lw=2.4, ms=8, mec="white", mew=1.0, label=l, zorder=3)
        A.set(xscale="log", yscale="log", ylim=(3, 150)); A.set_yticks([3, 10, 30, 100]); A.yaxis.set_major_formatter(fm)
        A.yaxis.set_minor_locator(NullLocator()); A.grid(axis="y", color="#E6E6E6", lw=.8, zorder=0)
        A.set_title(f"({'abc'[i]}) {e.capitalize()}: error", loc="left", fontweight="bold")
        B = ax[1, i]
        B.axhspan(0, 95, color="#FDF5F2", zorder=0, lw=0)
        for k, n in (("plan", "Lee-Valiant Sec.7 type"), ("ours", "ours")):
            d = V[(V.target == e) & (V.method == k)]; _, c, mk, ls = S[n]
            B.plot(d.L, 100 * d.cov_truth, color=c, marker=mk, ls=ls, lw=2.4, ms=8, mec="white", mew=1.0, zorder=3)
        B.axhline(95, c=INK, ls=":", lw=1.5)
        B.set(xscale="log", ylim=(0, 105), xlabel="Judgments"); B.set_xticks(Ls); B.xaxis.set_major_formatter(fm); B.xaxis.set_minor_locator(NullLocator())
        B.set_title(f"({'def'[i]}) {e.capitalize()}: coverage", loc="left", fontweight="bold")
    ax[1, 0].text(640, 84, "95% target", fontsize=13)
    ax[1, 0].text(640, 8, "below target", fontsize=12.5, color=ROSE, style="italic")
    ax[0, 0].set_ylabel("RMSE (items)"); ax[1, 0].set_ylabel("Coverage (%)")
    f.tight_layout(w_pad=1.6, h_pad=1.4)
    h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.07), fontsize=14)
    save(f, "fig3_misspecification_v6")


# ----------------------------------------------------------------------------------------------------------------
def fig4():
    f, ax = plt.subplots(1, 4, figsize=(11.5, 3.3), sharey=True)
    rng = np.random.default_rng(0)
    for i, (d, ttl) in enumerate((("persona", "Persona-E$^2$"), ("chaosnli", "ChaosNLI"), ("dices", "DICES"), ("cifar", "CIFAR-10H"))):
        A = []; pos = 0; ticks = []; labels = []
        for q, (l, c, mk) in QS.items():
            p = RES / f"exp76_{d}_{q}.csv"
            if not p.exists(): continue
            D = pd.read_csv(p); y = np.where(D.choice == "resolve", 1, D.ratio)
            new = q == "agree75" and d in ("dices", "cifar")
            bp = ax[i].boxplot([y], positions=[pos], widths=.55, patch_artist=True, showfliers=False, zorder=2,
                               medianprops=dict(color=INK, lw=1.8), whiskerprops=dict(color=c, lw=1.4), capprops=dict(color=c, lw=1.4),
                               boxprops=dict(fc=matplotlib.colors.to_rgba(c, .18), ec=c, lw=1.4))
            jx = pos + rng.uniform(-.2, .2, len(y))
            ax[i].scatter(jx, y, s=26, marker=mk, fc="white" if new else c, ec=c, lw=1.2 if new else .5, alpha=.95, zorder=3)
            ticks.append(pos)
            A.append(y); pos += 1
        A = np.concatenate(A)
        print(d, len(A), "narrower", (A < .9995).sum(), "equal", (abs(A - 1) <= .0005).sum(), "wider", (A > 1.0005).sum(), "median", round(float(np.median(A)), 3), "max", A.max())
        ax[i].axhline(1, c=INK, ls=":", lw=1.5, zorder=1)
        ax[i].set_xticks([]); ax[i].spines["bottom"].set_visible(True); ax[i].set_xlim(-.6, pos - .4)
        ax[i].set_ylim(0, 1.32); ax[i].set_yticks([0, .25, .5, .75, 1])
        ax[i].grid(axis="y", color="#E6E6E6", lw=.8, zorder=0)
        ax[i].set_title(f"({'abcd'[i]}) {ttl}", loc="left", fontweight="bold")
        ax[i].text(.98, .99, f"narrower in {(A < .9995).sum()}/{len(A)}\nmedian {np.median(A):.2f}", transform=ax[i].transAxes, ha="right", va="top", fontsize=12.5,
                   bbox=dict(fc="white", ec="none", alpha=.85, pad=1))
    ax[0].set_ylabel("Interval width ratio")
    ax[0].text(-.5, 1.02, "equal width", fontsize=12, va="bottom")
    f.tight_layout(w_pad=1.0)
    Hl = [plt.Line2D([], [], ls="", marker=mk, ms=8, mfc=c, mec=c, label=l) for l, c, mk in QS.values()] + [plt.Line2D([], [], ls="", marker="s", ms=8, mfc="white", mec=TEAL, mew=1.3, label="Strong agreement (held out)")]
    f.legend(handles=Hl, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.1), fontsize=13, handletextpad=.3, columnspacing=1.6)
    save(f, "fig4_width_v6")


# ----------------------------------------------------------------------------------------------------------------
def fig5():
    D = pd.read_csv(RES / "exp64b_price_bound_norm.csv")
    f, ax = plt.subplots(1, 2, figsize=(6.2, 3.2))
    for q, (l, c, mk) in QS.items():
        d = D[D["query"] == q]
        ax[0].scatter(d.U, d.PoR, color=c, marker=mk, s=52, alpha=.9, ec="white", lw=.6, label=l, zorder=3)
        ax[1].scatter(d.bound, d.PoR, color=c, marker=mk, s=52, alpha=.9, ec="white", lw=.6, zorder=3)
    rho = spearmanr(D.U, D.PoR).correlation; print("spearman U vs price", round(rho, 3), "n", len(D))
    ax[0].set(xscale="log", xlabel=r"Normalized squared bias $U$", ylabel="Price of robustness")
    ax[0].text(.06, .42, rf"Spearman $\rho={rho:.2f}$", transform=ax[0].transAxes, fontsize=12.5)
    ax[0].legend(loc="upper left", fontsize=12, handletextpad=.1, borderaxespad=.1)
    ax[0].set_title("(a) Squared bias", loc="left", fontweight="bold")
    v = [1, 10.5]; ax[1].plot(v, v, c=INK, ls=":", lw=1.5); ax[1].text(1.75, 2.9, "price = bound", fontsize=12.5)
    ax[1].set(xscale="log", xlabel="Upper bound on the price", ylim=(.9, 3.1), xlim=(.97, 11)); ax[1].set_xticks([1, 2, 5, 10])
    ax[1].xaxis.set_major_formatter(FormatStrFormatter("%g")); ax[1].xaxis.set_minor_locator(NullLocator())
    ax[1].set_title("(b) Upper bound", loc="left", fontweight="bold")
    for A in ax: A.grid(color="#EDEDED", lw=.8, zorder=0)
    f.tight_layout(w_pad=1.6)
    save(f, "fig5_price_v6")


for w in WHICH:
    globals()["fig" + w]()
