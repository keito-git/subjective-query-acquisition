"""Paper figures v8 (Figure 5 reference line fixed for the log axis; titles clarified) (Figures 1 and 2 redesigned; 3-5 as in v6) (PVLDB English version). Result panels read result CSVs only; Figures 1 and 2 use values of computed plans.
Style references: figures4papers (ImmunoStruct box plots with points, Dispersion panels: thick axes, fixed semantic colours,
legend outside the data area) and topconf-paper-figure-gallery / lab reference folder (framed stages with bold (a)-(e) titles,
math-labelled nodes, grey block arrows). All text in Times New Roman.
Usage: python3 fig_paper_v6.py <outdir> 1,2,3,4,5"""
import sys, pathlib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon, Wedge, Ellipse, Arc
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
def person(ax, x, y, c, s=1.0, ec="#4A4A4A", z=4):
    """Small person glyph: head and shoulders."""
    ax.add_patch(Circle((x, y + .62 * s), .36 * s, fc=c, ec=ec, lw=.6, zorder=z))
    ax.add_patch(Wedge((x, y - .30 * s), .62 * s, 0, 180, fc=c, ec=ec, lw=.6, zorder=z))


def cylinder(ax, x, y, w, h, fc="#E9EEF5", ec="#5A6B80", z=3):
    """Database icon."""
    e = h * .22
    ax.add_patch(Rectangle((x, y + e / 2), w, h - e, fc=fc, ec="none", zorder=z))
    ax.plot([x, x], [y + e / 2, y + h - e / 2], color=ec, lw=1.1, zorder=z + 1)
    ax.plot([x + w, x + w], [y + e / 2, y + h - e / 2], color=ec, lw=1.1, zorder=z + 1)
    ax.add_patch(Ellipse((x + w / 2, y + e / 2), w, e, fc=fc, ec=ec, lw=1.1, zorder=z))
    ax.add_patch(Ellipse((x + w / 2, y + h - e / 2), w, e, fc="#F7F9FC", ec=ec, lw=1.1, zorder=z + 2))
    for k in (1, 2):
        yy = y + e / 2 + k * (h - e) / 3
        ax.add_patch(Arc((x + w / 2, yy), w, e, theta1=180, theta2=360, ec=ec, lw=.8, zorder=z + 1))


def fig1():
    W, H = 160, 80
    f = plt.figure(figsize=(11.6, 11.6 * H / W))
    ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(2.5, H); ax.axis("off")
    VAL, EFF = TEAL, ROSE

    def box(x, y, w, h, fc="white", ec=GREY, ls="-", lw=1.2, r=1.0, z=1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, ls=ls, lw=lw, zorder=z))

    def arr(a, b, c=INK, lw=1.4, ls="-", z=6, ms=11, cs="arc3"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls, zorder=z, shrinkA=0, shrinkB=0, connectionstyle=cs))

    def block_arrow(x, y, w=3.4, h=4.2):
        ax.add_patch(Polygon([(x, y - h * .28), (x + w * .5, y - h * .28), (x + w * .5, y - h * .55), (x + w, y),
                              (x + w * .5, y + h * .55), (x + w * .5, y + h * .28), (x, y + h * .28)],
                             closed=True, fc="#CFCFCF", ec="#9A9A9A", lw=.9, zorder=3))

    def tx(x, y, s, **k):
        k.setdefault("va", "center"); k.setdefault("color", INK); k.setdefault("fontsize", 12)
        return ax.text(x, y, s, zorder=8, **k)

    # stage frames with titles above them
    stages = [(1, 37, "(a) Subjective aggregate query"), (41.5, 38.5, "(b) Robust planning"),
              (84.5, 35, "(c) Judgment acquisition"), (124, 35, "(d) Finite-database inference")]
    fills = ["#F7F7F7", "#F3F6FA", "#F7F7F7", "#F3F6FA"]
    y0, y1 = 12.5, 73.5
    for (x, w, t), fc in zip(stages, fills):
        box(x, y0, w, y1 - y0, fc, "#A9A9A9", ls=(0, (4, 2)), lw=1.1, r=1.4)
        tx(x + w / 2, 77.0, t, ha="center", fontsize=14, weight="bold")
    for x in (38.4, 80.4, 120.0):
        block_arrow(x, 43)

    # ---------------- (a) query ----------------
    cylinder(ax, 4.0, 56.5, 7.0, 10.5)
    tx(7.5, 54.0, r"$N$ items", ha="center", fontsize=12)
    # stacked item cards (repetition over items)
    for k, off in enumerate((2.0, 1.0, 0.0)):
        box(14.0 + off, 50.5 + off, 20.5, 18.0, "white", "#9A9A9A", lw=1.0, r=.8, z=3 + k)
    tx(15.2, 66.4, r"item $i$", fontsize=12, weight="bold")
    for j in range(3):
        ax.plot([15.2, 15.2 + (17.5 if j < 2 else 11)], [64.0 - 1.4 * j] * 2, color="#C4C4C4", lw=2.2, solid_capstyle="round", zorder=7)
    ans = [1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0]
    for j, v in enumerate(ans):
        person(ax, 16.4 + (j % 6) * 3.1, 58.3 - 3.5 * (j // 6), ROSE if v else SKY, s=1.05, z=7)
    tx(24.3, 51.9, r"$K_i$ of $M$ answer yes", ha="center", fontsize=11.5, color="#444444")
    arr((11.4, 61.5), (13.8, 61.5), "#777777", 1.1, ms=9)
    # query table with glyphs of g
    tx(18.5, 46.2, r"query $g(K)$", ha="center", fontsize=12.5, weight="bold", color=VAL)
    rows = [("majority", r"$\mathbf{1}[K>M/2]$", "step"), ("contested", r"$\mathbf{1}[0.4M\leq K\leq 0.6M]$", "box"), ("mean rate", r"$K/M$", "ramp")]
    for r, (nm, fx, kind) in enumerate(rows):
        yy = 41.2 - 6.2 * r
        tx(3.2, yy + 1.0, nm, fontsize=11.5)
        tx(3.2, yy - 1.4, fx, fontsize=11.0, color=VAL)
        gx, gy, gw, gh = 27.5, yy - 2.0, 7.0, 4.0
        ax.plot([gx, gx + gw], [gy, gy], color="#777777", lw=.9, zorder=6); ax.plot([gx, gx], [gy, gy + gh], color="#777777", lw=.9, zorder=6)
        xs = np.linspace(0, 1, 200)
        ys = {"step": (xs > .5) * 1.0, "box": ((xs >= .4) & (xs <= .6)) * 1.0, "ramp": xs}[kind]
        ax.plot(gx + gw * xs, gy + .15 + gh * .8 * ys, color=VAL, lw=1.7, zorder=7)
    box(3.0, 14.3, 33.0, 5.6, "white", VAL, lw=1.3, r=.8, z=5)
    tx(19.5, 17.1, r"answer $\theta=(1/N)\,\sum_{i} g(K_i)$", ha="center", fontsize=12.5)

    # ---------------- (b) planning ----------------
    # planning distribution pi0 as a small histogram
    bx, by = 44.0, 56.5
    hv = [.25, .55, .9, 1.0, .75, .5, .35, .3, .4, .55, .45, .3, .15]
    for j, v in enumerate(hv):
        ax.add_patch(Rectangle((bx + j * .85, by), .7, 7.0 * v, fc=matplotlib.colors.to_rgba(EFF, .55), ec=EFF, lw=.5, zorder=6))
    ax.plot([bx - .3, bx + 11.4], [by, by], color="#777777", lw=.9, zorder=6)
    tx(49.6, 66.6, r"$\pi_0(K)$", ha="center", fontsize=13, color=EFF)
    tx(49.6, 53.6, "may be wrong", ha="center", fontsize=11, color=EFF, style="italic")
    ax.add_patch(Circle((49.6, 44.0), 3.0, fc="white", ec=VAL, lw=1.6, zorder=6)); tx(49.6, 44.0, r"$g,M$", ha="center", fontsize=13)
    # convex program block
    box(56.2, 40.0, 23.0, 29.0, "white", INK, lw=1.5, r=1.0, z=5)
    tx(67.7, 66.2, "convex program", ha="center", fontsize=12.5, weight="bold")
    tx(67.7, 61.6, r"$\min\ E_{\pi_0}[a^2]+\mu E_{\pi_0}[m]$", ha="center", fontsize=11.0, color=EFF)
    ax.plot([58.0, 77.5], [58.2, 58.2], color="#DDDDDD", lw=1, zorder=6)
    tx(67.7, 55.3, "subject to", ha="center", fontsize=11, color="#555555")
    tx(67.7, 51.8, r"$E[a(s)\,|\,K]=g(K)$", ha="center", fontsize=11.5, color=VAL)
    tx(67.7, 48.6, r"for every $K=0,\dots,M$", ha="center", fontsize=11.0, color=VAL)
    arr((54.4, 60.0), (56.0, 60.0), EFF, 1.5, ls=(0, (3, 2)))
    arr((52.7, 44.6), (56.0, 50.2), VAL, 1.5)
    # resulting plan on the state lattice (computed plan, M = 12)
    m, x, s, a, t, ok = load_plan(); st = ok & (t > 1e-7)
    ox, oy, sx, sy = 48.5, 16.0, 1.55, 1.42
    for i in range(len(m)):
        if not ok[i] or m[i] == 12: continue
        for dx in (0, 1):
            j = np.where((m == m[i] + 1) & (x == x[i] + dx) & ok)[0]
            if len(j): ax.plot([ox + sx * m[i], ox + sx * m[j[0]]], [oy + sy * x[i], oy + sy * x[j[0]]], color="#D8D8D8", lw=.6, zorder=5)
    cm = plt.cm.Blues; nm = matplotlib.colors.Normalize(-.4, 2.5)
    for i in range(len(m)):
        if not ok[i]: continue
        if st[i]:
            ax.add_patch(Circle((ox + sx * m[i], oy + sy * x[i]), .55, fc=cm(nm(a[i])), ec=NAVY, lw=.9, zorder=7))
        else:
            ax.add_patch(Circle((ox + sx * m[i], oy + sy * x[i]), .30, fc="white", ec="#9C9C9C", lw=.7, zorder=7))
    ax.plot([ox - .9, ox + sx * 12.6], [oy - 1.0, oy - 1.0], color="#777777", lw=.9, zorder=6)
    ax.plot([ox - .9, ox - .9], [oy - 1.0, oy + sy * 12.4], color="#777777", lw=.9, zorder=6)
    tx(ox + sx * 12.6, oy - 2.4, r"$m$", ha="center", fontsize=11.5); tx(ox - 2.2, oy + sy * 12.0, r"$x$", ha="center", fontsize=11.5)
    tx(ox + .2, oy + sy * 10.6, r"stopping rule $\tau$,", fontsize=11.5)
    tx(ox + .2, oy + sy * 8.9, r"outputs $a(s)$", fontsize=11.5)
    arr((67.7, 39.8), (67.7, 34.8), INK, 1.4)

    # ---------------- (c) acquisition ----------------
    cylinder(ax, 87.0, 61.0, 6.0, 9.0)
    tx(95.0, 65.6, r"sample $n$ of $N$ items", fontsize=11.5)
    tx(95.0, 62.6, "without replacement", fontsize=11.5)
    items = [([0], "0.00"), ([1, 1, 1, 1, 1], "1.10"), ([1, 1, 0, 1, 1, 1, 1, 1], "1.21")]
    for r, (seq, out) in enumerate(items):
        yy = 54.0 - 11.0 * r
        tx(86.6, yy + 3.3, rf"item {r + 1}", fontsize=11.5, weight="bold")
        for j in range(12):
            if j < len(seq):
                person(ax, 87.8 + j * 1.95, yy - .5, ROSE if seq[j] else SKY, s=.82, z=7)
            else:
                ax.add_patch(Circle((87.8 + j * 1.95, yy - .2), .38, fc="white", ec="#C4C4C4", lw=.6, zorder=6))
        xs = 87.8 + (len(seq) - .5) * 1.95
        ax.plot([xs, xs], [yy - 2.2, yy + 1.9], color=NAVY, lw=1.6, zorder=8)
        arr((111.2, yy), (112.9, yy), INK, 1.1, ms=8)
        box(113.2, yy - 2.0, 5.6, 4.0, cm(nm(float(out))), NAVY, lw=1.2, r=.6, z=7)
        tx(116.0, yy, out, ha="center", fontsize=11.5, weight="bold", color="white" if float(out) > 1.55 else INK)
    tx(115.9, 59.3, r"$a(s)$", ha="center", fontsize=11.5)
    tx(102.0, 21.8, r"stopping in $s$ pays $(E[\varphi^*(K)\,|\,s])^2$,", ha="center", fontsize=11.5, color="#444444")
    tx(102.0, 18.8, r"each judgment costs $\mu$", ha="center", fontsize=11.5, color="#444444")
    tx(102.0, 15.4, "(Theorem 4.4)", ha="center", fontsize=10.5, color="#777777")
    ax.plot([87.0, 117.0], [25.0, 25.0], color="#DDDDDD", lw=1, zorder=5)

    # ---------------- (d) inference ----------------
    tx(141.5, 69.6, r"outputs rescaled to $Y_i\in[0,1]$", ha="center", fontsize=11.5)
    box(125.2, 59.5, 32.6, 7.0, "white", VAL, lw=1.3, r=.8, z=5)
    tx(141.5, 63.0, r"$E[Y_i\,|\,K_i]=u_1$ if $g(K_i)=1$, else $u_0$", ha="center", fontsize=11.0, color=VAL)
    # hypergeometric distribution of H
    hx, hy = 129.5, 46.0
    from scipy.stats import hypergeom
    pmf = hypergeom(200, 60, 40).pmf(np.arange(0, 21)); pmf = pmf / pmf.max()
    for j, v in enumerate(pmf[2:19]):
        ax.add_patch(Rectangle((hx + j * .95, hy), .78, 7.5 * v, fc=matplotlib.colors.to_rgba(VAL, .55), ec=VAL, lw=.5, zorder=6))
    ax.plot([hx - .3, hx + 16.6], [hy, hy], color="#777777", lw=.9, zorder=6)
    tx(hx + 8.0, hy - 1.8, r"$H\sim\mathrm{Hyp}(N,T,n)$", ha="center", fontsize=11.5)
    tx(149.3, 52.0, r"$D_t(T)$ depends", ha="center", fontsize=11.5, color=VAL)
    tx(149.3, 49.2, r"only on $T$", ha="center", fontsize=11.5, color=VAL)
    arr((141.5, 59.3), (141.5, 55.0), INK, 1.2, ms=9)
    # test statistic over candidate T (shape only)
    px0, py0, pw, ph = 129.0, 20.5, 24.0, 15.0
    T = np.linspace(0, 1, 300); Wc = 0.22 + 2.4 * (T - .47) ** 2 * (1 + .1 * (T > .47))
    thr = .55; inside = Wc < thr; lo, hi = T[inside].min(), T[inside].max()
    ax.add_patch(Rectangle((px0 + pw * lo, py0), pw * (hi - lo), ph * thr, fc="#DCE8F4", ec="none", zorder=5))
    ax.plot(px0 + pw * T, py0 + ph * np.minimum(Wc, 1.05), color=NAVY, lw=1.9, zorder=7)
    ax.plot([px0, px0 + pw], [py0 + ph * thr] * 2, color=ROSE, ls=(0, (3, 2)), lw=1.3, zorder=6)
    tx(px0 + pw + .5, py0 + ph * thr, r"$20$", fontsize=11.5, color=ROSE)
    ax.plot([px0 - .5, px0 + pw + 1.0], [py0, py0], color="#777777", lw=.9, zorder=6)
    ax.plot([px0 - .5, px0 - .5], [py0, py0 + ph + 1.6], color="#777777", lw=.9, zorder=6)
    tx(px0 + pw + 1.4, py0 - .2, r"$T$", fontsize=12); tx(px0 + .6, py0 + ph + 1.4, r"$W(T)$", fontsize=12, color=NAVY)
    xl, xh = px0 + pw * lo, px0 + pw * hi
    for xv in (xl, xh): ax.plot([xv, xv], [py0 - 2.4, py0 - 1.0], color=NAVY, lw=1.5, zorder=7)
    ax.plot([xl, xh], [py0 - 1.7] * 2, color=NAVY, lw=1.5, zorder=7)
    tx((xl + xh) / 2, py0 - 4.2, r"95% interval for $T$", ha="center", fontsize=12, color=NAVY, weight="bold")
    arr((141.5, 42.0), (141.5, 37.6), INK, 1.2, ms=9)

    # ---------------- legend ----------------
    ly = 6.0
    ax.plot([2, 7], [ly, ly], color=VAL, lw=2.0); tx(8.0, ly, r"fixed by the query ($g$, $M$): decides validity", fontsize=12, color=VAL)
    ax.plot([55, 60], [ly, ly], color=EFF, lw=2.0, ls=(0, (3, 2))); tx(61.0, ly, r"taken from $\pi_0$: changes only cost and width", fontsize=12, color=EFF)
    person(ax, 106.0, ly - .6, ROSE, s=.9); tx(107.4, ly, "yes", fontsize=12)
    person(ax, 113.0, ly - .6, SKY, s=.9); tx(114.4, ly, "no", fontsize=12)
    ax.plot([120.5, 120.5], [ly - 1.8, ly + 1.8], color=NAVY, lw=1.6); tx(121.6, ly, "stop", fontsize=12)
    ax.add_patch(Circle((129.0, ly), .55, fc=cm(nm(1.2)), ec=NAVY, lw=.9)); tx(130.2, ly, "stop state, color = output", fontsize=12)
    save(f, "fig1_overview_v7")


def fig2():
    m, x, s, a, t, ok = load_plan(); M = 12
    st = ok & (t > 1e-7)
    f, ax = plt.subplots(figsize=(5.0, 3.5))
    # regions where the majority is already decided
    ax.add_patch(Polygon([(7, 7), (12, 12), (12.45, 12.45), (12.45, 6.55), (6.55, 6.55)], closed=True, fc="#F4E4E0", ec="none", zorder=0))
    ax.add_patch(Polygon([(6, 0), (12, 6), (12.45, 6.45), (12.45, -.45), (5.55, -.45)], closed=True, fc="#E6EEF7", ec="none", zorder=0))
    ax.text(12.35, 10.3, "majority yes\ndecided", ha="right", va="center", fontsize=11, color=ROSE)
    ax.text(12.35, 1.2, "majority no\ndecided", ha="right", va="center", fontsize=11, color=NAVY)
    # transitions between states
    for i in range(len(m)):
        if not ok[i] or m[i] == M: continue
        for dx in (0, 1):
            j = np.where((m == m[i] + 1) & (x == x[i] + dx) & ok)[0]
            if len(j): ax.plot([m[i], m[j[0]]], [x[i], x[j[0]]], color="#CFCFCF", lw=.8, zorder=1)
    # example path of item 3 in Figure 1
    path = [(0, 0)]; seq = [1, 1, 0, 1, 1, 1, 1, 1]
    for v in seq: path.append((path[-1][0] + 1, path[-1][1] + v))
    P = np.array(path); ax.plot(P[:, 0], P[:, 1], color=GOLD, lw=3.2, alpha=.9, zorder=2, solid_capstyle="round")
    ax.text(3.0, 3.75, "one item", color="#9A6B12", fontsize=11, ha="right", rotation=0)
    c = ok & ~st
    ax.scatter(m[c], x[c], s=34, fc="white", ec="#8A8A8A", lw=.9, zorder=3)
    cmap = plt.cm.Blues; nm = matplotlib.colors.Normalize(-.4, 2.5)
    sc = ax.scatter(m[st], x[st], s=300, c=a[st], cmap=cmap, norm=nm, ec=NAVY, lw=1.1, zorder=4)
    pt = st & (s < 1 - 1e-6)
    ax.scatter(m[pt], x[pt], s=540, fc="none", ec=ROSE, ls=(0, (2.2, 1.6)), lw=1.4, zorder=3)
    for i in np.where(st)[0]:
        v = f"{a[i] + 0.:.1f}".replace("-0.0", "0.0").replace("-", "−")
        ax.text(m[i], x[i], v, ha="center", va="center", fontsize=9.0, color="white" if a[i] > 1.5 else INK, zorder=5)
    ax.set(xlabel=r"Judgments asked $m$", ylabel=r"Yes answers $x$", xlim=(-.6, 12.6), ylim=(-.6, 12.6))
    ax.set_xticks(range(0, 13, 2)); ax.set_yticks(range(0, 13, 2))
    cb = f.colorbar(sc, ax=ax, fraction=.045, pad=.02); cb.set_label(r"output $a(s)$", fontsize=12.5); cb.outline.set_linewidth(.8)
    H = [plt.Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="#8A8A8A", label="continue"),
         plt.Line2D([], [], ls="", marker="o", ms=10, mfc=cmap(.45), mec=NAVY, label="stop"),
         plt.Line2D([], [], ls="", marker="o", ms=12, mfc="none", mec=ROSE, mew=1.4, label="stop with probability\nbelow 1")]
    ax.legend(handles=H, loc="upper left", fontsize=10.5, handletextpad=.4, labelspacing=.7, borderaxespad=.2)
    save(f, "fig2_policy_v7")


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
    save(f, "fig3_misspecification_v7")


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
    save(f, "fig4_width_v7")


# ----------------------------------------------------------------------------------------------------------------
def fig5():
    D = pd.read_csv(RES / "exp64b_price_bound_norm.csv")
    f, ax = plt.subplots(1, 2, figsize=(6.2, 3.2))
    for q, (l, c, mk) in QS.items():
        d = D[D["query"] == q]
        ax[0].scatter(d.U, d.PoR, color=c, marker=mk, s=52, alpha=.9, ec="white", lw=.6, label=l, zorder=3)
        ax[1].scatter(d.bound, d.PoR, color=c, marker=mk, s=52, alpha=.9, ec="white", lw=.6, zorder=3)
    rho = spearmanr(D.U, D.PoR).correlation; print("spearman U vs price", round(rho, 3), "n", len(D))
    ax[0].set(xscale="log", xlabel=r"Normalized squared bias $U$", ylabel="Estimated price of robustness")
    ax[0].text(.06, .42, rf"Spearman $\rho={rho:.2f}$", transform=ax[0].transAxes, fontsize=12.5)
    ax[0].legend(loc="upper left", fontsize=12, handletextpad=.1, borderaxespad=.1)
    ax[0].set_title("(a) Bias and price", loc="left", fontweight="bold")
    v = np.geomspace(1, 3.1, 200); ax[1].plot(v, v, c=INK, ls=":", lw=1.5); ax[1].text(2.15, 2.78, "price = bound", fontsize=12.5, ha="left")
    ax[1].set(xscale="log", xlabel="Upper bound on the price", ylim=(.9, 3.1), xlim=(.97, 11)); ax[1].set_xticks([1, 2, 5, 10])
    ax[1].xaxis.set_major_formatter(FormatStrFormatter("%g")); ax[1].xaxis.set_minor_locator(NullLocator())
    ax[1].set_title("(b) Tightness of the bound", loc="left", fontweight="bold")
    for A in ax: A.grid(color="#EDEDED", lw=.8, zorder=0)
    f.tight_layout(w_pad=1.6)
    save(f, "fig5_price_v8")


for w in WHICH:
    globals()["fig" + w]()
