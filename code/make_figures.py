"""Figures 1 to 6 of the paper, drawn at journal size into ../figures/fig1.pdf ... fig6.pdf.

Every panel is drawn from the arrays in ../results; nothing is fitted here. Figure 1 repeats the
illustrative runs of method_illustration.py with the same seeds (about one minute).

Size: full text width of a two-column page (7.0 in), drawn at final size, so that the lettering is
8 pt (axis labels) and 7 pt (ticks, legends) in print. Text is set by LaTeX in Computer Modern; a
LaTeX installation is required.

Run from this folder:
    python make_figures.py            (all figures)
    python make_figures.py 2 3        (some figures)
    python make_figures.py --png DIR  (also PNG previews, 250 dpi, into DIR)
Numbers quoted in the captions are printed to standard output (../results/make_figures_log.txt).
"""
import os
import sys

if os.path.isdir("/Library/TeX/texbin"):
    os.environ["PATH"] = "/Library/TeX/texbin:" + os.environ["PATH"]

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import hsg
import method_illustration as fm                                             # drawing helpers of method_illustration.py

RES = "../results"
OUT = "../figures"
W2 = 7.0                                                            # full text width, inches

SURFACE, INK, INK2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]      # ordinal, light to dark
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#8a8984"
CAT = [BLUE, ORANGE, AQUA]
MARK = ["o", "s", "D", "^", "v", "P", "X"]
DASH, DOT = (0, (4, 2.5)), (0, (1, 1.8))
FS, FS2 = 8.0, 7.0                                                  # labels; ticks, legends, notes


def style():
    plt.rcParams.update({
        "text.usetex": True, "font.family": "serif", "font.size": FS,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        "axes.labelsize": FS, "axes.titlesize": FS, "xtick.labelsize": FS2, "ytick.labelsize": FS2,
        "legend.fontsize": FS2, "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3, "legend.columnspacing": 1.0, "legend.borderpad": 0.2,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4, "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5, "axes.labelpad": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlepad": 3.5,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "lines.linewidth": 1.0, "lines.markersize": 3.2, "grid.color": GRID, "grid.linewidth": 0.5,
        "pdf.fonttype": 42, "figure.constrained_layout.w_pad": 0.03, "figure.constrained_layout.h_pad": 0.03,
        "figure.constrained_layout.wspace": 0.03, "figure.constrained_layout.hspace": 0.04})


def tag(ax, letter, text=""):
    ax.set_title(f"({letter})" + (rf"\ \ {text}" if text else ""))


def note(ax, x, y, s, axes=False, **kw):
    kw.setdefault("fontsize", FS2)
    kw.setdefault("color", INK2)
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    if axes:
        kw["transform"] = ax.transAxes
    t = ax.text(x, y, s, **kw)
    t.set_in_layout(False)
    return t


def box(alpha=0.85):
    return dict(facecolor=SURFACE, edgecolor="none", pad=0.8, alpha=alpha)


def plain_log(ax, axis, ticks):
    """Logarithmic axis with the given ticks written as plain numbers."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_ticks(ticks)
    a.set_ticklabels([f"{t:g}" for t in ticks])
    a.set_minor_formatter(matplotlib.ticker.NullFormatter())


def decades(ax, axis, step=1):
    """Major ticks every `step` decades, minor ticks without labels."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    lo, hi = (ax.get_xlim() if axis == "x" else ax.get_ylim())
    e = np.arange(np.ceil(np.log10(lo) - 1e-9), np.floor(np.log10(hi) + 1e-9) + 1)
    e = e[(e % step) == 0] if step > 1 else e
    a.set_ticks(10.0 ** e)
    a.set_minor_locator(matplotlib.ticker.LogLocator(base=10.0, subs=(1.0,) if step > 1 else np.arange(2, 10), numticks=100))
    a.set_minor_formatter(matplotlib.ticker.NullFormatter())


def mean_se(a):
    a = np.asarray(a, dtype=float)
    return a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])


def save(fig, k, png):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/fig{k}.pdf")
    if png:
        fig.savefig(f"{png}/fig{k}.png", dpi=250)
    w, h = fig.get_size_inches()
    print(f"fig{k}.pdf written: {w:.2f} in x {h:.2f} in")
    plt.close(fig)


# -------------------------------------------------------------------------- Fig. 1: model and method
def fig1(png):
    """Fig. 1: lattice, RG step, flow of the coupling scale and block features (same seeds as method_illustration.py)."""
    fm.SURFACE = SURFACE
    T0, EPS, TC = fm.T0, fm.EPS, fm.TC
    fig, axs = plt.subplots(2, 3, figsize=(W2, 4.9), constrained_layout=True)

    def canvas(ax):
        ax.set_xlim(0, 10); ax.set_ylim(0, 9); ax.axis("off")

    def arrow(ax, a, b, lw=0.8):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=7), zorder=5)

    def ends(ax, pts_, ms=4.0):
        for E in pts_:
            ax.plot(*E, "o", ms=ms, mfc=INK, mec=INK, zorder=4)

    # ---- (a) the lattice
    ax = axs[0, 0]; canvas(ax); tag(ax, "a")
    r = np.random.default_rng([70, 1])
    fm.draw_block(ax, 0, (0.5, 7.7), (2.3, 7.7), r.standard_normal(1), (), lw=0.75, ms=3.0)
    note(ax, 1.4, 8.3, r"$n=0$", color=INK, ha="center")
    arrow(ax, (2.9, 7.95), (4.6, 7.95)); arrow(ax, (4.6, 7.45), (2.9, 7.45))
    note(ax, 3.75, 6.95, "RG step", ha="center")
    fm.draw_block(ax, 1, (5.2, 7.7), (9.5, 7.7), r.standard_normal(8), (0.17,), lw=0.75, ms=3.0, newest=1)
    note(ax, 5.2, 8.75, r"$n=1$", color=INK)
    arrow(ax, (9.1, 6.3), (9.1, 4.9))
    fm.draw_block(ax, 2, (0.5, 2.9), (9.5, 2.9), r.standard_normal(64), (0.16, 0.07), lw=0.55, ms=2.0, newest=1)
    note(ax, 0.5, 5.3, r"$n=2$", color=INK)

    # ---- (b) one RG step with numbers
    ax = axs[0, 1]; canvas(ax); tag(ax, "b")
    r = np.random.default_rng([70, 0])
    Tex = 0.5
    K = r.standard_normal((4, 2)) / Tex
    Kt = np.array([hsg.combine_g(K[a][None, :]) for a in range(4)])
    Kp = float(hsg.combine_g(K))
    print(f"Fig. 1(b): T = {Tex}, K' = {Kp:.3f}")
    yb = 7.7
    A_, B_ = np.array([0.4, yb]), np.array([3.5, yb])
    order = [3, 2, 1, 0]
    for Mid, a in zip(fm.middles(A_, B_, 4, 0.17), order):
        for E, j in ((A_, K[a, 0]), (B_, K[a, 1])):
            ax.plot([E[0], Mid[0]], [E[1], Mid[1]], color=fm.sign_colour(j), lw=0.8 * fm.width(j, 2.0), solid_capstyle="round", zorder=2)
        ax.plot(*Mid, "o", ms=3.2, mfc=SURFACE, mec=INK2, mew=0.7, zorder=3)
        if a in (0, 3):
            note(ax, Mid[0], Mid[1] + (0.5 if a == 0 else -0.5), rf"$a={a + 1}$", ha="center")
    ends(ax, (A_, B_))
    arrow(ax, (3.9, yb), (5.0, yb))
    A2, B2 = np.array([5.4, yb]), np.array([7.2, yb])
    for h_, a in zip((-0.85, -0.3, 0.3, 0.85), order):
        fm.arc(ax, A2, B2, h_, color=fm.sign_colour(Kt[a]), lw=0.8 * fm.width(Kt[a], 2.0), solid_capstyle="round", zorder=2)
    ends(ax, (A2, B2))
    note(ax, 6.3, yb + 1.3, r"$\tilde K_a$", color=INK, ha="center")
    arrow(ax, (7.6, yb), (8.3, yb))
    A3, B3 = np.array([8.6, yb]), np.array([9.7, yb])
    ax.plot([A3[0], B3[0]], [yb, yb], color=fm.sign_colour(Kp), lw=0.8 * fm.width(Kp, 2.0), solid_capstyle="round", zorder=2)
    ends(ax, (A3, B3))
    note(ax, 9.15, yb + 0.55, r"$K'$", color=INK, ha="center")
    note(ax, 0.3, 5.6, r"$\tanh\tilde K_a=\tanh K_{a1}\tanh K_{a2}$", color=INK)
    note(ax, 0.3, 4.95, r"$K'=\tilde K_1+\tilde K_2+\tilde K_3+\tilde K_4$", color=INK)
    cols = (1.0, 3.3, 5.6, 8.1)
    yt = 4.1
    for cx, h_ in zip(cols, (r"$a$", r"$K_{a1}$", r"$K_{a2}$", r"$\tilde K_a$")):
        note(ax, cx, yt, h_, color=INK, ha="center")
    ax.plot([0.3, 9.5], [yt - 0.38, yt - 0.38], color=INK2, lw=0.5)
    for a in range(4):
        y = yt - 0.85 - 0.62 * a
        note(ax, cols[0], y, rf"${a + 1}$", color=INK, ha="center")
        for cx, v in zip(cols[1:], (K[a, 0], K[a, 1], Kt[a])):
            note(ax, cx, y, rf"${v:+.2f}$", color=fm.sign_colour(v), ha="center")
    y = yt - 0.85 - 0.62 * 4
    ax.plot([0.3, 9.5], [y + 0.36, y + 0.36], color=INK2, lw=0.5)
    note(ax, cols[2], y - 0.05, r"$K'=$", color=INK, ha="center")
    note(ax, cols[3], y - 0.05, rf"${Kp:+.2f}$", color=fm.sign_colour(Kp), ha="center")

    # ---- (c) square lattice and the Migdal-Kadanoff bond moving
    ax = axs[0, 2]; canvas(ax); tag(ax, "c")
    h_ = 0.72
    ox, oy = 0.2, 3.4
    for i in range(5):
        for j in range(5):
            if i < 4:
                ax.plot([ox + i * h_, ox + (i + 1) * h_], [oy + j * h_] * 2, color=GREY, lw=1.1 if j % 2 == 0 else 0.7,
                        ls="-" if j % 2 == 0 else (0, (2.5, 1.6)), zorder=1)
            if j < 4:
                ax.plot([ox + i * h_] * 2, [oy + j * h_, oy + (j + 1) * h_], color=GREY, lw=1.1 if i % 2 == 0 else 0.7,
                        ls="-" if i % 2 == 0 else (0, (2.5, 1.6)), zorder=1)
    for i in range(5):
        for j in range(5):
            keep = i % 2 == 0 and j % 2 == 0
            ax.plot(ox + i * h_, oy + j * h_, "o", ms=3.8 if keep else 2.8, mfc=INK if keep else SURFACE, mec=INK if keep else INK2,
                    mew=0.6, zorder=3)
    cx_, cy_ = ox + 2 * h_, oy + 1 * h_
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ax.plot([cx_, cx_ + dx * h_], [cy_, cy_ + dy * h_], color=INK, lw=1.3, zorder=2)
    ax.plot(cx_, cy_, "o", ms=3.6, mfc=SURFACE, mec=INK, mew=1.0, zorder=4)
    note(ax, ox + 2 * h_, oy - 0.7, "square lattice", ha="center")
    arrow(ax, (3.7, oy + 2 * h_), (5.9, oy + 2 * h_))
    note(ax, 4.8, oy + 2 * h_ + 1.0, "Migdal--", ha="center"); note(ax, 4.8, oy + 2 * h_ + 0.45, "Kadanoff", ha="center")
    ox2 = 6.8
    H = 2 * h_
    for i in range(3):
        for j in range(3):
            P_ = np.array([ox2 + i * H, oy + j * H])
            for d in ((1, 0), (0, 1)):
                if (d[0] and i < 2) or (d[1] and j < 2):
                    Q_ = P_ + H * np.array(d)
                    for hh in (-0.27, 0.27):
                        m = fm.arc(ax, P_, Q_, hh, color=GREY, lw=0.9, zorder=1)
                        ax.plot(*m, "o", ms=2.5, mfc=SURFACE, mec=INK2, mew=0.6, zorder=3)
    for i in range(3):
        for j in range(3):
            ax.plot(ox2 + i * H, oy + j * H, "o", ms=3.8, mfc=INK, mec=INK, zorder=4)
    note(ax, ox2 + H, oy - 0.7, "two branches", ha="center")

    # ---- (d) flow of the coupling scale
    ax = axs[1, 0]
    gens, Pf = 18, 1 << 17
    temps = (0.30, 0.50, 0.70, 0.80, 0.86, 0.88, 0.90, 0.96, 1.20, 2.00)
    nn = np.arange(gens + 1)
    lo = 0.02
    for k, T in enumerate(temps):
        s = fm.flow_scale(T, (2, 4), Pf, gens, [71, k])
        near = abs(T - TC) < 0.005
        ok = s > 2e-3
        ax.plot(nn[ok], s[ok], color=INK if near else (BLUE if T < TC else ORANGE), lw=1.3 if near else 1.0, zorder=3)
        if k == 0:
            flow_ref = s[gens - 8]
        if s[-1] > lo:
            note(ax, gens + 0.35, s[-1], rf"${T:.2f}$", color=INK)
        else:
            j = int(np.argmax(s < lo))
            ne = j - 1 + np.log(s[j - 1] / lo) / np.log(s[j - 1] / max(s[j], 1e-300))
            note(ax, ne - 0.35, lo * 1.9, rf"${T:.2f}$", color=INK, ha="right")
    note(ax, gens + 0.35, 250, r"$T$", color=INK)
    s2 = fm.flow_scale(0.1, (2, 2), Pf, gens, [71, 99])
    ok = s2 > 2e-3
    ax.plot(nn[ok], s2[ok], color=GREY, lw=1.0, ls=DASH, zorder=2)
    g = np.array([gens - 8.0, gens - 3.0])
    ax.plot(g, 1.9 * flow_ref * 2 ** (0.255 * (g - g[0])), color=INK2, lw=0.8, ls=DOT)
    note(ax, g[0] - 0.3, 1.9 * flow_ref * 1.35, r"$\propto2^{\theta n}$", ha="right")
    ax.set_yscale("log"); ax.set_ylim(0.012, 500); ax.set_xlim(0, gens + 3.4)
    ax.set_xticks(range(0, gens + 1, 4)); ax.set_xticks(nn, minor=True); decades(ax, "y")
    ax.set_xlabel(r"generation $n$"); ax.set_ylabel(r"coupling scale $\bar K_n$")
    tag(ax, "d")

    # ---- (e), (f) couplings and features of single blocks across the input window
    shown = (6, 10, 14, 18)
    N, P = 801, 1 << 15
    x = np.linspace(-1, 1, N)
    cnt = fm.Counter(N, shown, keep=3, node=N // 2)
    hsg.pool_columns_g([72, 0], P, max(shown), T0 * (1 + EPS * x), cnt, 200)
    for ax, feat in ((axs[1, 1], False), (axs[1, 2], True)):
        for row, g in enumerate(shown[::-1]):
            Kg = cnt.keep[g]
            f = (lambda k: 0.4 * np.tanh(k)) if feat else (lambda k: np.clip(k / cnt.s[g] * 0.115, -0.47, 0.47))
            ax.axhline(row, color=GRID, lw=0.6, zorder=1)
            for m in (2, 1):
                ax.plot(x, row + f(Kg[:, m]), color=GREY, lw=0.5, alpha=0.8, zorder=2)
            y = row + f(Kg[:, 0])
            pos = Kg[:, 0] > 0
            edge = np.r_[False, pos[1:] != pos[:-1]]
            ax.plot(x, np.where(pos | edge, y, np.nan), color=BLUE, lw=1.1, zorder=3)
            ax.plot(x, np.where(~pos | edge, y, np.nan), color=ORANGE, lw=1.1, zorder=3)
        zs = [cnt.cnt[g].mean() for g in shown[::-1]]
        print("Fig. 1(e): sign changes per block:", {g: round(float(z), 3) for g, z in zip(shown[::-1], zs)})
        ax.set_yticks(range(len(shown)))
        if feat:
            ax.set_yticklabels([])
        else:
            ax.set_yticklabels([rf"\shortstack[r]{{$n={g}$\\$Z=" + (f"{z:.2f}" if z < 0.1 else f"{z:.2g}") + "$}"
                                for g, z in zip(shown[::-1], zs)])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(shown) - 0.42); ax.set_xlim(-1, 1); ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(r"input $x$")
    tag(axs[1, 1], "e", r"coupling $K^{(n)}/\bar K_n$")
    tag(axs[1, 2], "f", r"feature $\tanh K^{(n)}$")
    save(fig, 1, png)


# ------------------------------------------------------------ Fig. 2: statistics of the sign changes
def fig2(png):
    """Fig. 2: statistics of the sign changes at T0 = 0.3 (data: crossing_statistics.npz)."""
    A = np.load(f"{RES}/crossing_statistics.npz")
    c0 = 3
    fig, axes = plt.subplots(2, 2, figsize=(W2, 3.95), constrained_layout=True)
    axs = axes.ravel()

    ax = axs[0]
    nu = A["pK0"] * A["absa"]
    steps = np.arange(1, A["s"].shape[1])
    for (q, name, target, lab, dy), c, mk in zip(((A["chi0"], r"$A_n$", 1.0, r"$d_s/2=1$", 0.035),
                                                   (nu, r"$\nu$", 0.7448, r"$\zeta=0.7448$", 0.035),
                                                   (A["s"], r"$\bar K_n$", 0.25519, r"$\theta=0.2552$", 0.035)), CAT, MARK):
        m, se = mean_se(np.log2(q[:, 1:, c0] / q[:, :-1, c0]))
        ax.axhline(target, color=INK2, lw=0.6, ls=DASH, zorder=1)
        note(ax, 23.6, target + dy, lab, ha="right", va="bottom")
        ax.errorbar(steps, m, yerr=se, color=c, lw=1.0, marker=mk, ms=3.0, mec=SURFACE, mew=0.4, capsize=0, elinewidth=0.6,
                    label=name, zorder=3)
    ax.set_xlabel(r"generation $n$")
    ax.set_ylabel(r"$\log_2$ of the ratio, $n\to n+1$")
    ax.set_xticks(range(2, 24, 4)); ax.set_xticks(range(1, 24), minor=True)
    ax.set_xlim(0.3, 23.7); ax.set_ylim(0.0, 1.15)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.47))
    tag(ax, "a")

    ax = axs[1]
    pK0 = A["pK0"].mean(axis=0)[:, c0]; chi0 = A["chi0"].mean(axis=0)[:, c0]; nu0 = nu.mean(axis=0)[:, c0]
    fd = A["fd"].mean(axis=0); dl = A["deltas"]
    for g, c, mk in zip((10, 14, 18, 22), RAMP[1:], MARK):
        sel = nu0[g - 1] * dl <= 0.05
        ax.plot(chi0[g - 1] * dl[sel], fd[g - 1, sel] / (4 * pK0[g - 1]), ls="none", marker=mk, ms=3.0, color=c,
                mec=SURFACE, mew=0.35, label=rf"$n={g}$", zorder=3)
    xx = np.geomspace(2e-3, 3e2, 300)
    aq = A["quant"][21, c0] / chi0[21]
    v = aq[None, :] * xx[:, None]
    ax.plot(xx, np.mean(v / np.tanh(v) - 1.0, axis=1), color=INK, lw=0.9, zorder=2, label="theory")
    ax.plot(xx[xx < 30], xx[xx < 30] ** 2 / 3, color=INK2, lw=0.6, ls=DASH, zorder=1)
    e1 = float(np.mean(aq))
    ax.plot(xx[xx > 1.5], e1 * xx[xx > 1.5] - 1.0, color=INK2, lw=0.6, ls=DOT, zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-13, 1e4); ax.set_xlim(2e-7, 2e3)
    decades(ax, "x", 3); decades(ax, "y", 4)
    note(ax, 5e-6, 3e-6, r"$\propto\delta^2$", ha="right")
    note(ax, 30, 0.6, r"$\propto|\delta|$", ha="left")
    ax.set_xlabel(r"separation over step width, $A_n\delta$")
    ax.set_ylabel(r"$\langle(f-f')^2\rangle/4\rho_0$")
    ax.legend(loc="upper left", handlelength=1.2)
    tag(ax, "b")

    ax = axs[2]
    Ssign = 1.0 - 2.0 * A["flip"].mean(axis=0)
    tt = np.linspace(0, 2.6, 200)
    ax.plot(tt, np.exp(-2 * tt), color=INK, lw=0.9, ls=DASH, label=r"$e^{-2\tau}$", zorder=2)
    for g, c, mk in zip((14, 18, 22, 24), RAMP[1:], MARK):
        tau = nu0[g - 1] * dl
        sel = (tau > 2e-3) & (tau <= 2.6)
        ax.plot(tau[sel], Ssign[g - 1, sel], color=c, lw=0.8, marker=mk, ms=2.8, mec=SURFACE, mew=0.35, label=rf"$n={g}$", zorder=3)
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xlabel(r"scaled separation, $\tau=\nu|x-x'|$")
    ax.set_ylabel(r"sign kernel $\mathcal S(\tau)$")
    ax.set_xlim(0, 2.6); ax.set_ylim(-0.04, 1.02)
    ax.legend(loc="upper right")
    tag(ax, "c")
    ax = axs[3]
    ax.axhline(1, color=INK, lw=0.8)
    shown = {n: (color, marker) for n, color, marker in zip((10, 14, 18, 22), RAMP[1:], MARK)}
    offsets = []
    for n in range(10, len(fd) + 1):
        g = n - 1
        sel = nu0[g] * dl <= 0.05
        x = chi0[g] * dl[sel]
        v = dl[sel, None] * A["quant"][g, c0].astype(float)
        stable = np.maximum(v, 1e-12)
        theory = np.where(v > 1e-4, stable / np.tanh(stable) - 1, v**2 / 3).mean(axis=1)
        ratio = fd[g, sel] / (4 * pK0[g] * theory)
        offsets.extend(abs(ratio - 1))
        color, marker = shown.get(n, (GREY, "."))
        ax.plot(x, ratio, ls="none", marker=marker, color=color,
                ms=2.7 if n in shown else 2, zorder=3 if n in shown else 1)
    print(f"Fig. 2(d): {len(offsets)} ratios; maximum |ratio - 1| = {max(offsets):.6f}")
    ax.set_xscale("log")
    ax.set_xlim(axs[1].get_xlim())
    decades(ax, "x", 3)
    ax.set_xlabel(r"separation over step width, $A_n\delta$")
    ax.set_ylabel("measured / predicted")
    tag(ax, "d")
    save(fig, 2, png)


# --------------------------------------------------------- Fig. 3: capacity predicted from crossings
def fig3(png):
    """Fig. 3: capacity predicted from the crossing statistics against the mean over six measurement
    pools per window (data: capacity_comparison.npz; at T0 = 0.5 three of the six pools are in
    calibration_replicas.npz)."""
    C = dict(np.load(f"{RES}/capacity_comparison.npz"))
    eps, Ms, sv = C["eps"], C["Ms"], C["s_values"]
    pools = np.concatenate([C["caps_seed_T0.5"], np.load(f"{RES}/calibration_replicas.npz")["extra_caps"]], axis=0)
    assert pools.shape[0] == C["caps_seed_T0.3"].shape[0] == 6       # six measurement pools per window at both temperatures
    C["meas_T0.5"], C["se_T0.5"] = mean_se(pools)
    for key in ("T0.3", "T0.5"):                                     # domain of panel (c): grid-resolved, strong coupling, C >= 5
        gen_ok = (C[f"Kbar_{key}"] >= 10.0)[None, :] & (C[f"Z_{key}"] <= int(C["N"]) / 20)
        C[f"wide_{key}"] = gen_ok[:, :, None, None] & (C[f"meas_{key}"] >= 5.0)
        rel = ((C[f"meas_{key}"] - C[f"printed_{key}"]) / C[f"meas_{key}"])[C[f"dom_printed_{key}"]]
        print(f"Fig. 3(b) {key}: {rel.size} settings, r.m.s. {100 * np.sqrt(np.mean(rel ** 2)):.3f} %, largest {100 * np.abs(rel).max():.2f} %")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3), constrained_layout=True)

    ax = axs[0]
    ie, i_s, key = 1, 2, "T0.3"
    meas, se, th, cusp = C[f"meas_{key}"], C[f"se_{key}"], C[f"printed_{key}"], C[f"psi_{key}"]
    n = np.arange(1, meas.shape[1] + 1)
    n0 = int(n[C[f"Kbar_{key}"] >= 10.0].min())
    ax.axvspan(0.5, n0 - 0.5, color=GRID, alpha=0.7, lw=0)
    for iM, (M, c, mk) in enumerate(zip(Ms, CAT, MARK)):
        ax.plot(n, cusp[ie, :, iM, i_s], color=c, lw=0.7, ls=DASH, zorder=1)
        in_domain = C[f"dom_closed_{key}"][ie, :, iM, i_s]
        cubic = C[f"closed_{key}"][ie, :, iM, i_s]
        ax.plot(n, np.where(in_domain, cubic, np.nan), color=INK, lw=0.8, ls=DOT, zorder=2)
        ax.plot(n, th[ie, :, iM, i_s], color=c, lw=1.1, zorder=2)
        ax.errorbar(n, meas[ie, :, iM, i_s], yerr=se[ie, :, iM, i_s], ls="none", marker=mk, ms=3.0, color=c,
                    mec=SURFACE, mew=0.4, capsize=0, elinewidth=0.6, zorder=3)
        note(ax, 24.6, meas[ie, -1, iM, i_s], rf"${M}$", color=INK)
    note(ax, 24.6, meas[ie, -1, -1, i_s] * 3.0, r"$M$", color=INK)
    h = [Line2D([], [], ls="none", marker="o", ms=3.0, color=INK2, label="measured"),
         Line2D([], [], color=INK2, lw=1.1, label="theory"),
         Line2D([], [], color=INK2, lw=0.7, ls=DASH, label=r"$M\Psi(u)$"),
         Line2D([], [], color=INK, lw=0.8, ls=DOT, label="closed form")]
    ax.legend(handles=h, loc="upper left")
    ax.set_yscale("log"); ax.set_xlim(0.5, 27.8); ax.set_ylim(0.3, 3000)
    ax.set_xticks(range(4, 25, 4)); ax.set_xticks(range(1, 25), minor=True); decades(ax, "y")
    ax.set_xlabel(r"generation $n$"); ax.set_ylabel(r"capacity $C$")
    tag(ax, "a")

    def cloud(ax, xf, yf):
        for key, fill in (("T0.3", True), ("T0.5", False)):
            dom = C[f"dom_printed_{key}"]
            for k, (c, mk) in enumerate(zip(RAMP, MARK)):
                d = dom[:, :, :, k]
                ax.plot(xf(key)[:, :, :, k][d], yf(key)[:, :, :, k][d], ls="none", marker=mk, ms=2.3,
                        color=c if fill else "none", mec=SURFACE if fill else c, mew=0.25 if fill else 0.5, zorder=3)
        return [Line2D([], [], ls="none", marker=mk, ms=3.0, color=c, mec=SURFACE, mew=0.3, label=rf"${s_:g}$")
                for s_, c, mk in zip(sv, RAMP, MARK)]

    ax = axs[1]
    ax.axhspan(0.94, 1.06, color=GRID, alpha=0.8, lw=0)
    ax.axhline(1.0, color=INK2, lw=0.6)
    h = cloud(ax, lambda k: C[f"printed_{k}"], lambda k: C[f"meas_{k}"] / C[f"printed_{k}"])
    ax.set_xscale("log"); ax.set_ylim(0.8, 1.2); ax.set_xlim(7, 1500); decades(ax, "x")
    ax.set_xlabel(r"predicted capacity"); ax.set_ylabel(r"measured / predicted")
    ax.legend(handles=h, loc="upper center", ncol=5, columnspacing=0.6, handletextpad=0.0, title=r"read-out noise $s$",
              title_fontsize=FS2)
    h2 = [Line2D([], [], ls="none", marker="o", ms=3.0, color=INK2, mec=SURFACE, mew=0.3, label=r"$T_0=0.3$"),
          Line2D([], [], ls="none", marker="o", ms=3.0, color=SURFACE, mec=INK2, mew=0.6, label=r"$T_0=0.5$")]
    leg = ax.get_legend(); ax.add_artist(leg)
    ax.legend(handles=h2, loc="lower center", ncol=2, handletextpad=0.0)
    tag(ax, "b")

    ax = axs[2]                                                      # colour: generation (one hue, light to dark)
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    cmap, norm = LinearSegmentedColormap.from_list("gen", RAMP), Normalize(7, 24)
    for key, fill in (("T0.3", True), ("T0.5", False)):
        dom = C[f"wide_{key}"]                                       # (eps, generation, M, s)
        u = C[f"Zeff_{key}"][:, :, None, None] / (Ms[None, None, :, None] * sv[None, None, None, :] ** 2) * np.ones(dom.shape)
        y = C[f"meas_{key}"] / Ms[None, None, :, None]
        gen = np.arange(1, dom.shape[1] + 1)[None, :, None, None] * np.ones(dom.shape)
        order = np.argsort(gen[dom], kind="stable")
        col = cmap(norm(gen[dom][order]))
        ax.scatter(u[dom][order], y[dom][order], s=5.5, marker="o", linewidths=0.25 if fill else 0.55,
                   facecolors=col if fill else "none", edgecolors=SURFACE if fill else col, zorder=3)
    uu = np.geomspace(1e-4, 1e4, 400)
    ax.plot(uu, 0.5 * (np.sqrt(uu * uu + 4 * uu) - uu), color=INK, lw=1.0, zorder=4, label=r"$\Psi(u)$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-4, 1e4); ax.set_ylim(3e-3, 1.5)
    decades(ax, "x", 2); decades(ax, "y")
    ax.set_xlabel(r"$u=Z_{\rm eff}/Ms^2$"); ax.set_ylabel(r"capacity per feature, $C/M$")
    h = [Line2D([], [], color=INK, lw=1.0, label=r"$\Psi(u)$"),
         Line2D([], [], ls="none", marker="o", ms=3.0, color=RAMP[2], mec=SURFACE, mew=0.3, label=r"$T_0=0.3$"),
         Line2D([], [], ls="none", marker="o", ms=3.0, color=SURFACE, mec=RAMP[2], mew=0.6, label=r"$T_0=0.5$")]
    ax.legend(handles=h, loc="lower right", handletextpad=0.3)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02, aspect=28, ticks=[8, 12, 16, 20, 24])
    cb.set_label(r"generation $n$", labelpad=2); cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.4, length=2)
    tag(ax, "c")
    save(fig, 3, png)


# ------------------------------------------------------------- Fig. 4: prediction across block sizes
def fig4(png):
    """Fig. 4: deviation of the capacity predicted from generation n0 = 14 against the distance n - n0
    (data: extrapolation_drift.npz, written by extrapolation_drift.py)."""
    A = np.load(f"{RES}/extrapolation_drift.npz")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.25), constrained_layout=True, sharey=True)
    series = ((2, "published exponents", BLUE, "o", "-"), (4, r"exponents of $n=10$--$14$", ORANGE, "s", "-"),
              (6, r"exponents of $n=14$--$24$", AQUA, "D", DASH), (8, "same generation", GREY, "^", DOT))
    for ax, tag_, letter in zip(axs, ("T0.3", "T0.5"), "ab"):
        rows = A[f"by_distance_{tag_}"]
        ax.axhline(0.0, color=INK2, lw=0.6)
        for col, lab, c, mk, ls in series:
            ax.plot(rows[:, 0], rows[:, col], color=c, lw=1.0, ls=ls, marker=mk, ms=3.0, mec=SURFACE, mew=0.35, label=lab, zorder=3)
        for d, n in rows[:, :2]:
            note(ax, d, 4.25, f"{int(n)}", ha="center", fontsize=FS2 - 1)
        note(ax, 0.55, 4.25, "settings", ha="right", fontsize=FS2 - 1)
        ax.set_xlim(-1.3, 10.5); ax.set_ylim(-4.0, 4.7); ax.set_xticks(range(1, 11))
        ax.set_xlabel(r"distance in generations, $n-n_0$")
        tag(ax, letter, rf"$T_0={tag_[1:]}$")
    axs[0].set_ylabel(r"measured $-$ predicted (\%)")
    axs[0].legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), handlelength=2.2)
    save(fig, 4, png)


# --------------------------------------------------------------------------- Fig. 5: Fourier targets
def fig5(png):
    """Fig. 5: frequency selectivity of the features (data: fourier_targets.npz)."""
    B = np.load(f"{RES}/fourier_targets.npz")
    tones, tone_axes = plt.subplots(1, 2, figsize=(W2, 2.45), constrained_layout=True)

    ax = tone_axes[0]
    ks, gens = B["ks"], B["gens"]
    ie, iM, i_s = 0, 1, 1
    for c, g, mk in zip(RAMP, (12, 14, 16, 18, 20), MARK):
        ig = int(np.flatnonzero(gens == g)[0])
        ax.plot(ks, B["pred"][ie, ig, 0, iM, i_s], color=c, lw=1.0, zorder=3)
        ax.plot(ks, B["meas"][ie, ig, 0, iM, i_s], ls="none", marker=mk, ms=3.0, color=c, mec=SURFACE, mew=0.35, zorder=4,
                label=rf"${g}$")
    ax.set_xscale("log"); ax.set_xlim(3.5, 1800); ax.set_ylim(-0.02, 1.04); plain_log(ax, "x", [10, 100, 1000])
    ax.set_xlabel(r"wave number $k$ of the target"); ax.set_ylabel(r"explained fraction $R^2$")
    ax.legend(loc="upper right", title=r"generation $n$", title_fontsize=FS2, ncol=2, columnspacing=0.8, handletextpad=0.1)
    tag(ax, "a")

    ax = tone_axes[1]
    picks = [int(np.argmin(np.abs(ks - k0))) for k0 in (16.0, 67.0, 275.0)]
    for c, ik, mk in zip(CAT, picks, MARK):
        ok = B["Z"][ie] <= int(B["N"]) / 20
        ax.plot(gens[ok], B["pred"][ie, ok, 0, iM, i_s, ik], color=c, lw=1.0, zorder=3)
        ax.plot(gens[ok], B["meas"][ie, ok, 0, iM, i_s, ik], ls="none", marker=mk, ms=3.0, color=c, mec=SURFACE, mew=0.35, zorder=4,
                label=rf"$k={ks[ik]:.0f}$")
        ax.plot(gens[ok], B["pred"][ie, ok, 1, iM, i_s, ik], color=c, lw=0.8, ls=DASH, zorder=3)
        ax.plot(gens[ok], B["meas"][ie, ok, 1, iM, i_s, ik], ls="none", marker=mk, ms=3.0, mfc=SURFACE, mec=c, mew=0.7, zorder=4)
        ax.axhline(float(B["ceiling"][0, ik]), color=c, lw=0.6, ls=DOT, zorder=1)
    ax.set_xlim(6.5, gens[-1] + 0.5); ax.set_ylim(-0.02, 1.3); ax.set_xticks(range(8, 24, 4)); ax.set_xticks(gens, minor=True)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"generation $n$"); ax.set_ylabel(r"explained fraction $R^2$")
    ax.legend(loc="upper center", ncol=3, columnspacing=0.8, handletextpad=0.1)
    tag(ax, "b")

    save(tones, 5, png)


# ------------------------------------------------------------------------ Fig. 6: shared input error
def fig6(png):
    """Fig. 6: capacity with a temperature error (data: input_error.npz)."""
    R = np.load(f"{RES}/input_error.npz")
    eps, Ms, sv, rs, gens = R["eps"], R["Ms"], R["s_values"], R["rs"], R["gens"]
    meas, se, pred, bound, Z, edges = R["meas"], R["se"], R["pred"], R["bound"], R["Z"], R["edges"]
    N = int(R["N"])
    fig, axs = plt.subplots(2, 3, figsize=(W2, 4.5), constrained_layout=True)
    ie, iM, i_s = 0, len(Ms) - 1, 0
    RC = RAMP[1:]

    for it, ax in enumerate(axs[0, :2]):
        ax.plot(gens, pred[ie, :, 0, it, iM, i_s], color=GREY, lw=0.9, zorder=2)
        ax.plot(gens, meas[ie, :, 0, it, iM, i_s], ls="none", marker="o", ms=2.8, color=GREY, mec=SURFACE, mew=0.35, zorder=3)
        note(ax, gens[-1] + 0.6, meas[ie, -1, 0, it, iM, i_s], r"$0$", color=INK)
        note(ax, gens[-1] + 0.6, meas[ie, -1, 0, it, iM, i_s] * 2.6, r"$r$", color=INK)
        for ir, (r, c, mk) in enumerate(zip(rs, RC, MARK)):
            ax.plot([gens[0] - 0.5, gens[-1] + 0.3], [bound[ir]] * 2, color=c, lw=0.7, ls=DASH, zorder=1)
            ax.plot(gens, pred[ie, :, ir + 1, it, iM, i_s], color=c, lw=1.1, zorder=2)
            ax.errorbar(gens, meas[ie, :, ir + 1, it, iM, i_s], yerr=se[ie, :, ir + 1, it, iM, i_s], ls="none", marker=mk, ms=3.0,
                        color=c, mec=SURFACE, mew=0.35, capsize=0, elinewidth=0.6, zorder=3)
            note(ax, gens[-1] + 0.6, bound[ir], rf"${r:g}$", color=INK)
        h = [Line2D([], [], ls="none", marker="o", ms=3.0, color=INK2, label="measured"),
             Line2D([], [], color=INK2, lw=1.1, label="theory"),
             Line2D([], [], color=INK2, lw=0.7, ls=DASH, label=r"$C_{\max}(r)$")]
        ax.legend(handles=h, loc="upper left", ncol=1)
        ax.set_yscale("log"); ax.set_xlim(gens[0] - 0.9, gens[-1] + 4.6); ax.set_ylim(1.5, 6000)
        ax.set_xticks(range(8, 25, 4)); ax.set_xticks(gens, minor=True); decades(ax, "y")
        ax.set_xlabel(r"generation $n$"); ax.set_ylabel(r"capacity $C$")
        tag(ax, "ab"[it], ("common error" if it == 0 else "independent errors"))

    ax = axs[0, 2]
    rr = np.geomspace(1.5e-3, 0.2, 200)
    ax.plot(rr, [hsg.precision_bound_continuum(x) for x in rr], color=INK, lw=1.0, zorder=2)
    ax.plot(rr, 1.0 / (rr * np.sqrt(np.pi)), color=INK2, lw=0.7, ls=DOT, zorder=1)
    for je, mk in zip(range(len(eps)), MARK):
        for jM, c in zip(range(len(Ms)), CAT):
            top = meas[je, :, 1:, 0, jM, i_s].max(axis=0)
            ax.plot(rs * (1.0 + 0.07 * (je - 0.5)), top, ls="none", marker=mk, ms=3.6, color=c, mec=SURFACE, mew=0.4, zorder=3 + jM)
    h = [Line2D([], [], color=INK, lw=1.0, label=r"$C_{\max}(r)$"), Line2D([], [], color=INK2, lw=0.7, ls=DOT, label=r"$1/r\sqrt\pi$")]
    l1 = ax.legend(handles=h, loc="upper right"); ax.add_artist(l1)
    h = [Line2D([], [], ls="none", marker="o", ms=3.4, color=c, mec=SURFACE, mew=0.4, label=rf"$M={M}$") for M, c in zip(Ms, CAT)]
    h += [Line2D([], [], ls="none", marker=mk, ms=3.4, color=INK2, mec=SURFACE, mew=0.4, label=rf"$\varepsilon={e:g}$") for e, mk in zip(eps, MARK)]
    ax.legend(handles=h, loc="lower left", handletextpad=0.1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1.5e-3, 0.2); ax.set_ylim(3, 500)
    decades(ax, "x"); decades(ax, "y")
    ax.set_xlabel(r"relative input error $r$"); ax.set_ylabel(r"largest capacity over $n$")
    tag(ax, "c")

    ax = axs[1, 0]
    ir, js = 2, 2
    ax.plot([gens[0] - 0.5, gens[-1] + 0.3], [bound[ir]] * 2, color=INK2, lw=0.7, ls=DASH, zorder=1)
    note(ax, gens[0] - 0.4, bound[ir] * 1.13, rf"$C_{{\max}}={bound[ir]:.1f}$", va="bottom")
    for jM, (M, c, mk) in enumerate(zip(Ms, CAT, MARK)):
        ax.plot(gens, pred[ie, :, ir + 1, 0, jM, js], color=c, lw=1.1, zorder=2)
        ax.errorbar(gens, meas[ie, :, ir + 1, 0, jM, js], yerr=se[ie, :, ir + 1, 0, jM, js], ls="none", marker=mk, ms=3.0, color=c,
                    mec=SURFACE, mew=0.4, capsize=0, elinewidth=0.6, zorder=3)
        note(ax, gens[-1] + 0.6, meas[ie, -1, ir + 1, 0, jM, js], rf"${M}$", color=INK)
    note(ax, gens[-1] + 0.6, meas[ie, -1, ir + 1, 0, -1, js] * 1.35, r"$M$", color=INK)
    nh = int(np.flatnonzero(Z[ie] <= N / 20)[-1])
    if nh < len(gens) - 1:
        ax.axvspan(gens[nh] + 0.5, gens[-1] + 0.5, color=GRID, alpha=0.7, lw=0)
    ax.set_yscale("log"); ax.set_xlim(gens[0] - 0.9, gens[-1] + 4.6); ax.set_ylim(1.4, 40)
    plain_log(ax, "y", [2, 5, 10, 20]); ax.set_xticks(range(8, 25, 4)); ax.set_xticks(gens, minor=True)
    ax.set_xlabel(r"generation $n$"); ax.set_ylabel(r"capacity $C$")
    tag(ax, "d")

    ax = axs[1, 1]
    ax.axhspan(0.94, 1.06, color=GRID, alpha=0.8, lw=0)
    ax.axhline(1.0, color=INK2, lw=0.6)
    npts = 0
    for it, (key, fill) in enumerate((("domain_common", True), ("domain_independent", False))):
        dom = R[key]
        m_ = meas[:, :, 1:, it]
        cond = meas[:, :, :1, it] * pred[:, :, 1:, it] / pred[:, :, :1, it]
        npts += int(dom.sum())
        for ir, (r, c, mk) in enumerate(zip(rs, RC, MARK)):
            d = dom[:, :, ir]
            if d.any():
                ax.plot(cond[:, :, ir][d], (m_ / cond)[:, :, ir][d], ls="none", marker=mk, ms=2.3, color=c if fill else "none",
                        mec=SURFACE if fill else c, mew=0.25 if fill else 0.5, zorder=3)
    print("Fig. 6(e): points drawn", npts)
    shown = R["domain_common"].any(axis=(0, 1)) | R["domain_independent"].any(axis=(0, 1))
    shown = shown.reshape(len(rs), -1).any(axis=1)                   # input errors with at least one point in the panel
    h = [Line2D([], [], ls="none", marker=mk, ms=3.0, color=c, mec=SURFACE, mew=0.3, label=rf"${r:g}$")
         for r, c, mk, ok in zip(rs, RC, MARK, shown) if ok]
    l1 = ax.legend(handles=h, loc="upper center", ncol=4, columnspacing=0.6, handletextpad=0.0, title=r"relative input error $r$",
                   title_fontsize=FS2)
    ax.add_artist(l1)
    h = [Line2D([], [], ls="none", marker="o", ms=3.0, color=INK2, mec=SURFACE, mew=0.3, label="common"),
         Line2D([], [], ls="none", marker="o", ms=3.0, color=SURFACE, mec=INK2, mew=0.6, label="independent")]
    ax.legend(handles=h, loc="lower center", ncol=2, handletextpad=0.0)
    ax.set_xscale("log"); ax.set_ylim(0.8, 1.2); decades(ax, "x")
    ax.set_xlabel(r"$C_{\rm meas}(0)\,[C(r)/C(0)]_{\rm pred}$")
    ax.set_ylabel(r"$[C(r)/C(0)]_{\rm meas}/[C(r)/C(0)]_{\rm pred}$")
    tag(ax, "e")

    ax = axs[1, 2]
    js = 2
    for jM, (M, c, mk) in enumerate(zip(Ms, CAT, MARK)):
        for k, (ls, fill) in enumerate((("-", True), (DASH, False))):
            em, ep = edges[0, ie, :, jM, js, k, 0], edges[0, ie, :, jM, js, k, 1]
            ok = ~np.isnan(ep)
            if ok.any():
                ax.plot(rs[ok], ep[ok], color=c, lw=1.0, ls=ls, zorder=2)
            ok = ~np.isnan(em)
            if ok.any():
                ax.plot(rs[ok], em[ok], ls="none", marker=mk, ms=3.6, color=c if fill else SURFACE, mec=SURFACE if fill else c,
                        mew=0.4 if fill else 0.8, zorder=3)
    h = [Line2D([], [], color=c, lw=1.0, marker=mk, ms=3.4, mec=SURFACE, mew=0.4, label=rf"$M={M}$") for M, c, mk in zip(Ms, CAT, MARK)]
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(0.0, 0.62))
    note(ax, 0.0023, 23.5, "fall (open, dashed)", ha="left"); note(ax, 0.0023, 9.2, "rise (filled)", ha="left")
    ax.set_xscale("log"); ax.set_xlim(2e-3, 0.15); ax.set_ylim(gens[0] - 0.5, gens[-1] + 0.5); decades(ax, "x")
    ax.set_yticks(range(8, 25, 4))
    ax.set_xlabel(r"relative input error $r$"); ax.set_ylabel(r"generation of half maximum")
    tag(ax, "f")
    save(fig, 6, png)


FIGS = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6}

if __name__ == "__main__":
    args = sys.argv[1:]
    png = None
    if "--png" in args:
        i = args.index("--png")
        png = args[i + 1]
        del args[i:i + 2]
    style()
    for k in ([int(a) for a in args] or sorted(FIGS)):
        FIGS[k](png)
