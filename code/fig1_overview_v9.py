"""
fig1_overview_v9.py – Figure 1 overview (v8 layout reworked: orthogonal arrows, one-line titles, no empty panels) of robust judgment acquisition.

Style: symbolic diagram following the lab reference figures (LLM-KSC architecture
style) and the accepted AURA figure (f6_aura_overview_v3.py). No data plots,
no person icons, no database cylinders, no pill chips, no number badges.

Notation follows sec1_3.tex (Section 3.1 problem def + Section 3.2 overview)
and sec4.tex (Theorem 4.4, D_t(T), H~Hyp(N,T,n), W(T) < 20) exactly.

Usage:
    python -I fig1_overview_v8.py <output_dir>

Writes:
    <output_dir>/fig1_overview_v8.pdf
    <output_dir>/fig1_overview_v8.png  (300 dpi)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrow, FancyArrowPatch, FancyBboxPatch

# ── typography ────────────────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "pdf.fonttype": 42,
})

# ── palette ───────────────────────────────────────────────────────────────────
INK  = "#262626"
GREY = "#8C8C8C"
TEAL = "#1A7A6E"   # validity (fixed by g and M)
RED  = "#B5483F"   # planning (from π_0)

BG_A = "#EEF3F3"   # (a) light teal-grey
BG_B = "#D4EDE7"   # (b) stronger teal – core novelty highlight
BG_C = "#EBF4F0"   # (c) very light teal
BG_D = "#EEF0F8"   # (d) light blue-purple

N_TEAL = "#CFE5EA"  # circle node: input/query
N_SAND = "#F6E3C6"  # circle node: planning/output
N_PURP = "#E2DCEE"  # circle node: state / stopping


# ── drawing helpers ───────────────────────────────────────────────────────────
class D:
    def __init__(self, ax):
        self.ax = ax

    def rrect(self, x, y, w, h, fc="white", ec=INK, lw=0.9,
              r=1.0, ls="-", z=2):
        self.ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

    def stack(self, x, y, w, h, fc, n=2, dx=1.5, dy=-1.5,
              r=1.0, labels=None):
        """Stacked module layers (back to front). labels= top→bottom iteration tags."""
        for k in range(n, 0, -1):
            self.rrect(x + k * dx, y + k * dy, w, h,
                       fc=fc, ec=GREY, lw=0.6, r=r, z=1)
        self.rrect(x, y, w, h, fc=fc, ec=INK, lw=0.9, r=r, z=2)
        if labels:
            for kk, lab in enumerate(labels):
                self.ax.text(
                    x + w + kk * dx + 0.5,
                    y + kk * dy + 0.4,
                    lab, ha="left", va="bottom",
                    fontsize=5.8, color=GREY, zorder=6)

    def node(self, x, y, lab, fc=N_TEAL, r=2.2, fs=8.0):
        self.ax.add_patch(
            Circle((x, y), r, fc=fc, ec=INK, lw=0.9, zorder=4))
        self.ax.text(x, y - 0.1, lab,
                     ha="center", va="center",
                     fontsize=fs, zorder=5)

    def cell(self, x, y, top, bot, cw=5.6, ch=5.0,
             fc="#F9F5EC", ec=INK):
        """Two-row cell: top label above divider, bot label below."""
        self.rrect(x - cw / 2, y - ch / 2, cw, ch,
                   fc=fc, ec=ec, lw=0.8, r=0.5, z=3)
        self.ax.plot([x - cw / 2, x + cw / 2], [y, y],
                     color=ec, lw=0.5, zorder=4)
        self.ax.text(x, y + ch / 4, top,
                     ha="center", va="center", fontsize=7.5, zorder=5)
        self.ax.text(x, y - ch / 4, bot,
                     ha="center", va="center", fontsize=7.5, zorder=5)

    def arr(self, p, q, c=INK, lw=0.9, ls="-",
            cs="arc3", ms=7, z=4):
        self.ax.add_patch(FancyArrowPatch(
            p, q,
            arrowstyle="-|>", mutation_scale=ms,
            color=c, lw=lw, ls=ls,
            connectionstyle=cs, zorder=z,
            shrinkA=0, shrinkB=0))

    def blkarr(self, x, y, dx=4.0):
        """Fat grey block arrow pointing right."""
        self.ax.add_patch(FancyArrow(
            x, y, dx, 0,
            width=2.2, head_width=4.4, head_length=1.8,
            length_includes_head=True,
            fc="#D0D0D0", ec="#6E6E6E", lw=0.7, zorder=3))

    def vblock(self, x, y, w, h, text, fc="white",
               ec=INK, lw=1.6, fs=8.0):
        """Tall rounded block with rotated text – used for SOCP."""
        self.rrect(x, y, w, h, fc=fc, ec=ec, lw=lw, r=1.4, z=3)
        self.ax.text(x + w / 2, y + h / 2, text,
                     rotation=90, ha="center", va="center",
                     fontsize=fs, zorder=4, linespacing=1.1)

    def t(self, x, y, s, **kw):
        kw.setdefault("ha", "center")
        kw.setdefault("va", "center")
        kw.setdefault("fontsize", 8)
        self.ax.text(x, y, s, zorder=6, **kw)



def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)
    XM, YM = 140.0, 53.0
    fig = plt.figure(figsize=(7.0, 7.0 * YM / XM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, XM); ax.set_ylim(0, YM); ax.set_aspect("equal"); ax.axis("off")
    d = D(ax)
    FT, FB = 5.5, 46.0          # frame bottom / top
    panels = [(1, 29, BG_A, "(a) Subjective Query"), (31, 70, BG_B, "(b) Robust Planning"),
              (72, 103, BG_C, "(c) Judgment Acquisition"), (105, 139, BG_D, "(d) Finite-Database Inference")]
    for x0, x1, fc, ttl in panels:
        d.rrect(x0, FT, x1 - x0, FB - FT, fc=fc, ec=GREY, lw=0.6, r=1.6, ls=(0, (4, 3)), z=0)
        d.t((x0 + x1) / 2, FB + 3.2, ttl, fontsize=8.6, weight="bold")
    for bx in (28.6, 69.6, 102.6):
        d.blkarr(bx, 26.0, dx=2.8)

    # (a) items x_i with yes counts K_i, query values g(K_i), answer theta
    rows = [(39.0, "1"), (30.0, "2"), (16.0, "N")]
    for y, k in rows:
        d.cell(6.5, y, rf"$x_{{{k}}}$", rf"$K_{{{k}}}$", cw=5.4, ch=6.4)
        d.arr((9.2, y), (12.6, y))
        d.node(15.4, y, rf"$g(K_{{{k}}})$", fc=N_TEAL, r=2.8, fs=6.6)
        d.arr((18.2, y), (20.6, y))
    d.t(6.5, 23.6, r"$\vdots$", fontsize=10); d.t(15.4, 23.6, r"$\vdots$", fontsize=10)
    d.vblock(20.6, 11.5, 6.2, 31.5, r"$\theta=\frac{1}{N}\sum_{i}\,g(K_i)$", fc="white", lw=1.0, fs=8.0)
    d.t(13.0, 8.3, r"$K_i$ of $M$ people say yes", fontsize=6.4, color="#555555")

    # (b) robust planning: g, M fix the constraint; pi_0 enters only the objective
    d.node(35.6, 34.0, r"$g,M$", fc=N_TEAL, r=2.8, fs=7.6)
    d.node(35.6, 17.0, r"$\pi_0$", fc=N_SAND, r=2.8, fs=8.0)
    d.arr((38.4, 34.0), (52.0, 34.0), c=TEAL, lw=1.1)
    d.arr((38.4, 17.0), (52.0, 17.0), c=RED, lw=1.1, ls=(0, (3, 2)))
    d.t(44.6, 40.0, r"$E[a(s)\,|\,K]=g(K)$" + "\n" + r"for every $K$", fontsize=6.3, color=TEAL, linespacing=1.15)
    d.t(45.2, 11.6, r"$\min\ E_{\pi_0}[a^2]$" + "\n" + r"$+\,\mu E_{\pi_0}[m]$", fontsize=6.6, color=RED, linespacing=1.15)
    d.vblock(52.0, 9.0, 6.6, 34.5, "convex program (SOCP)", fc="white", lw=1.8, fs=8.0)
    d.node(65.0, 34.0, r"$\tau_s$", fc=N_PURP, r=2.8, fs=8.0)
    d.node(65.0, 17.0, r"$a(s)$", fc=N_PURP, r=2.8, fs=7.6)
    d.arr((58.6, 34.0), (62.2, 34.0)); d.arr((58.6, 17.0), (62.2, 17.0))
    d.t(65.0, 28.6, "stop", fontsize=6.4, color="#555555"); d.t(65.0, 22.4, "output", fontsize=6.4, color="#555555")
    d.t(50.5, 7.0, r"for each state $s=(m,x)$", fontsize=6.4, color="#555555")

    # (c) acquisition: for each sampled item, walk the states and stop with prob. tau_s
    LX, LY, LW, LH = 73.5, 12.0, 25.0, 31.0
    for k in (2, 1):
        d.rrect(LX + 1.7 * k, LY - 1.7 * k, LW, LH, fc=BG_C, ec=GREY, lw=0.6, r=1.2, z=1)
    d.rrect(LX, LY, LW, LH, fc="white", ec=INK, lw=0.9, r=1.2, z=2)
    d.t(LX + LW - 0.6, LY + LH - 1.8, r"$i=1$", fontsize=6.0, color=GREY, ha="right")
    d.t(LX + LW + 1.7 - 0.6, LY - 1.7 + 0.75, r"$i=2$", fontsize=5.2, color=GREY, ha="right")
    d.t(LX + LW + 3.4 - 0.6, LY - 3.4 + 0.75, r"$i=n$", fontsize=5.2, color=GREY, ha="right")
    d.t(LX + 8.6, LY + LH - 3.6, r"item $i$ of $n$ sampled", fontsize=6.6, color="#555555")
    xs = [78.0, 84.5, 91.0]
    for x, lab in zip(xs, [r"$s_0$", r"$s_1$", r"$s_2$"]):
        d.node(x, 31.0, lab, fc=N_PURP, r=2.2, fs=7.4)
    d.arr((80.2, 31.0), (82.3, 31.0)); d.arr((86.7, 31.0), (88.8, 31.0)); d.arr((93.2, 31.0), (95.0, 31.0))
    d.t(96.6, 31.0, r"$\cdots$", fontsize=9)
    d.t(81.25, 33.7, "ask", fontsize=5.8, color="#555555"); d.t(87.75, 33.7, "ask", fontsize=5.8, color="#555555")
    d.arr((91.0, 28.8), (91.0, 21.0))
    d.t(90.2, 24.9, r"stop w.p. $\tau_{s}$", fontsize=6.2, color="#555555", ha="right")
    d.rrect(85.0, 15.0, 12.0, 6.0, fc=N_PURP, ec=INK, lw=0.9, r=0.7, z=4)
    d.t(91.0, 18.0, r"output $a(s_i)$", fontsize=7.2)

    # (d) inference over candidate counts T
    QX, QY, QW, QH = 106.5, 12.0, 19.5, 31.0
    for k in (2, 1):
        d.rrect(QX + 1.7 * k, QY - 1.7 * k, QW, QH, fc=BG_D, ec=GREY, lw=0.6, r=1.2, z=1)
    d.rrect(QX, QY, QW, QH, fc="white", ec=INK, lw=0.9, r=1.2, z=2)
    d.t(QX + QW - 0.6, QY + QH - 1.8, r"$T=0$", fontsize=6.0, color=GREY, ha="right")
    d.t(QX + QW + 1.7 - 0.6, QY - 1.7 + 0.75, r"$T=1$", fontsize=5.2, color=GREY, ha="right")
    d.t(QX + QW + 3.4 - 0.6, QY - 3.4 + 0.75, r"$T=N$", fontsize=5.2, color=GREY, ha="right")
    cx = QX + QW / 2 - 0.6
    d.rrect(cx - 8.0, 33.5, 16.0, 5.6, fc="white", ec=INK, lw=0.8, r=0.6, z=4)
    d.t(cx, 36.3, r"$Y_1,\dots,Y_n\in[0,1]$", fontsize=6.8)
    d.rrect(cx - 8.0, 22.6, 16.0, 7.4, fc=N_TEAL, ec=INK, lw=0.8, r=0.6, z=4)
    d.t(cx, 26.3, r"$D_t(T)$" + "\n" + r"$H\sim\mathrm{Hyp}(N,T,n)$", fontsize=6.4, linespacing=1.2)
    d.rrect(cx - 8.0, 13.8, 16.0, 5.6, fc="white", ec=INK, lw=0.8, r=0.6, z=4)
    d.t(cx, 16.6, r"keep $T$ if $W(T)<20$", fontsize=6.6)
    d.arr((cx, 33.5), (cx, 30.0)); d.arr((cx, 22.6), (cx, 19.4))
    d.arr((cx + 8.0, 16.6), (130.6, 16.6), z=7)
    d.rrect(130.6, 11.8, 7.6, 9.6, fc=N_SAND, ec=INK, lw=1.0, r=0.7, z=4)
    d.t(134.4, 16.6, "95%\ninterval\nfor $T$", fontsize=6.8, linespacing=1.05)

    # legend
    LY0 = 3.0
    ax.plot([2.0, 6.5], [LY0, LY0], color=TEAL, lw=1.3, zorder=5)
    d.t(7.3, LY0, r"fixed by $g$ and $M$ (validity)", ha="left", fontsize=6.8, color=TEAL)
    ax.plot([40.0, 44.5], [LY0, LY0], color=RED, lw=1.3, ls=(0, (3, 2)), zorder=5)
    d.t(45.3, LY0, r"taken from $\pi_0$ (cost and width only)", ha="left", fontsize=6.8, color=RED)
    for k in (2, 1):
        d.rrect(85.0 + 0.6 * k, LY0 - 1.3 - 0.6 * k, 4.0, 2.6, fc="white", ec=GREY, lw=0.5, r=0.4, z=4)
    d.rrect(85.0, LY0 - 1.3, 4.0, 2.6, fc="white", ec=INK, lw=0.7, r=0.4, z=5)
    d.t(91.6, LY0, "stacked layers: repeated for each item or each $T$", ha="left", fontsize=6.8, color="#444444")

    stem = "fig1_overview_v9"
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.01)


if __name__ == "__main__":
    main()
