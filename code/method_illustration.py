"""Illustration of the method: the lattice, the RG step and the features (drawing helpers for Fig. 1).

Panels: (a) construction of the hierarchical lattice (2, 4) and the direction of an RG step;
(b) one RG step (decimation) on one unit, with a numerical example checked against the brute-force
sum over the middle spins; (c) why the same step is not closed on a square or cubic lattice and what
the Migdal-Kadanoff approximation does; (d) RG flow of the coupling scale s_n (standard deviation of
the block coupling) at several temperatures, reference lattice and the lattice without a spin-glass
phase; (e) block couplings K^(n)(T) of four generations across the input window (pool, fixed
wiring); (f) the features tanh K^(n) of the same blocks.

Printed in addition (descriptive): the number of sign changes
of a block coupling between 0.35 T_c and 0.70 T_c on the reference lattice at small block lengths,
the temperature range in which Wang, Machta and Katzgraber (2015) counted crossings on the cubic
lattice at L = 12.

Seeds: example of (b) [70, 0]; drawings [70, 1], [70, 2]; flow [71, k]; traces [72, 0]; wide window [73, 0].
Run from this folder:  python method_illustration.py > ../results/method_illustration_log.txt
This draws an extended version of Fig. 1 into ../figures/method_rg.pdf and .png and prints the numbers
above; make_figures.py imports the drawing helpers for Fig. 1. "quick" as first argument uses smaller
pools for a fast preview.
"""
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hsg

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"
TC = 0.88          # reference model: bisection gives 0.878-0.883 (results/models_statistics_log.txt)
T0, EPS = 0.3, 0.1

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "legend.frameon": False, "axes.titlesize": 9.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def sign_colour(v):
    return BLUE if v >= 0 else ORANGE


def width(v, scale=1.0):
    return 0.7 + 1.3 * min(abs(v) / scale, 2.0)


def middles(A, B, p, spread):
    A, B = np.asarray(A, float), np.asarray(B, float)
    d = B - A
    L = np.hypot(*d)
    nrm = np.array([-d[1], d[0]]) / L
    return [(A + B) / 2 + nrm * spread * L * (k - (p - 1) / 2) for k in range(p)]


def lattice(gen, A, B, p, spreads):
    """Bonds [(P, Q)] and inner spins [(point, generation at which it appears)] of a block."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    if gen == 0:
        return [(A, B)], []
    bonds, spins = [], []
    for M in middles(A, B, p, spreads[0]):
        spins.append((M, gen))
        for P_, Q_ in ((A, M), (M, B)):
            b_, s_ = lattice(gen - 1, P_, Q_, p, spreads[1:])
            bonds += b_
            spins += s_
    return bonds, spins


def draw_block(ax, gen, A, B, J, spreads, p=4, lw=1.0, ms=5.0, newest=1):
    bonds, spins = lattice(gen, A, B, p, spreads)
    for (P_, Q_), j in zip(bonds, J):
        ax.plot([P_[0], Q_[0]], [P_[1], Q_[1]], color=sign_colour(j), lw=lw * width(j), solid_capstyle="round", zorder=2)
    for M, g in spins:
        new = g == newest
        ax.plot(*M, "o", ms=ms * (0.8 if new else 1.0), mfc=SURFACE if new else INK2, mec=INK2, mew=0.9, zorder=3)
    for E in (A, B):
        ax.plot(*E, "o", ms=ms * 1.25, mfc=INK, mec=INK, zorder=4)


def arrow(ax, a, b, text=None, dy=0.28, rad=0.0, fs=8.0, **kw):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2, shrinkA=0, shrinkB=0,
                                                    connectionstyle=f"arc3,rad={rad}"), zorder=5)
    if text:
        note(ax, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, text, ha="center", va="bottom", fontsize=fs, **kw)


def arc(ax, A, B, h, **kw):
    t = np.linspace(0, 1, 40)
    A, B = np.asarray(A, float), np.asarray(B, float)
    d = B - A
    nrm = np.array([-d[1], d[0]]) / np.hypot(*d)
    pts = A[None] + t[:, None] * d[None] + (4 * h * t * (1 - t))[:, None] * nrm[None]
    ax.plot(pts[:, 0], pts[:, 1], **kw)
    return pts[20]


def canvas(ax, title):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.6)          # the panel is about 10 : 8.6, so the drawing units are nearly square
    ax.axis("off")
    ax.set_title(title)


def note(ax, x, y, s, **kw):
    kw.setdefault("fontsize", 7.6)
    kw.setdefault("color", INK2)
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    ax.text(x, y, s, **kw).set_in_layout(False)


def flow_scale(T, lat, P, gens, seed):
    b, p = lat
    r = np.random.default_rng(seed)
    K = hsg.draw_couplings(r, P, "gauss") / T
    s = [K.std()]
    for _ in range(gens):
        K = hsg.combine_g(K[r.integers(0, P, (P, p, b))])
        s.append(K.std())
    return np.array(s)


class Counter:
    """Counts sign changes of every pool member along the temperature grid and keeps some columns."""

    def __init__(self, N, gens, keep=3, node=None):
        self.cnt, self.last, self.s = {}, {}, {}
        self.keep = {g: np.empty((N, keep)) for g in gens}
        self.node = node

    def __call__(self, g, i, K):
        sg = K > 0
        c = (sg[1:] != sg[:-1]).sum(axis=0)
        if g in self.last:
            c = c + (sg[0] != self.last[g])
        self.cnt[g] = self.cnt.get(g, 0) + c
        self.last[g] = sg[-1]
        if g in self.keep:
            self.keep[g][i:i + K.shape[0]] = K[:, :self.keep[g].shape[1]]
        if self.node is not None and i <= self.node < i + K.shape[0]:
            self.s[g] = K[self.node - i].std()


if __name__ == "__main__":
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    out = sys.argv[2] if len(sys.argv) > 2 else "../figures/method_rg"
    t0 = time.time()
    fig, axs = plt.subplots(2, 3, figsize=(15.0, 9.4), constrained_layout=True)

    # ---------------------------------------------------------------- (a) the lattice
    ax = axs[0, 0]
    canvas(ax, "(a) The lattice: every bond is again a small lattice")
    r = np.random.default_rng([70, 1])
    ya = 7.2
    draw_block(ax, 0, (0.4, ya), (2.0, ya), r.standard_normal(1), ())
    note(ax, 1.2, ya - 0.4, "generation 0\n1 bond, length 1", ha="center", va="top")
    arrow(ax, (2.5, ya), (4.3, ya), "every bond becomes\n4 branches × 2 bonds", dy=0.2, fs=7.6)
    draw_block(ax, 1, (4.8, ya), (7.9, ya), r.standard_normal(8), (0.2,), newest=1)
    note(ax, 9.0, ya, "generation 1\n8 bonds\nlength 2", ha="center")
    arrow(ax, (9.0, ya - 0.75), (9.0, 5.25), None)
    note(ax, 9.0, 5.05, "again", ha="center", va="top")
    draw_block(ax, 2, (0.5, 2.9), (7.9, 2.9), r.standard_normal(64), (0.21, 0.07), lw=0.75, ms=3.2, newest=1)
    note(ax, 9.0, 2.75, "generation 2\n64 bonds\nlength 4\n⋮\ngeneration n\n8ⁿ bonds\nlength 2ⁿ", ha="center")
    note(ax, 0.1, 5.75, "Each bond has its own random J, fixed for good (blue J > 0,\norange J < 0, thickness |J|). "
         "Open circles: the newest spins.")
    note(ax, 0.1, 0.2, "An RG step goes the other way: sum over the newest spins,\none generation back.", color=INK,
         fontsize=7.9, fontweight="bold")

    # ---------------------------------------------------------------- (b) one RG step
    ax = axs[0, 1]
    canvas(ax, "(b) One RG step (decimation): exact on this lattice")
    r = np.random.default_rng([70, 0])
    Tex = 0.5
    K = r.standard_normal((4, 2)) / Tex
    Kt = np.array([hsg.combine_g(K[a][None, :]) for a in range(4)])        # one branch each
    Kp = hsg.combine_g(K)
    chk = hsg.check_unit_g(2, 4, trials=20, seed=3)
    print(f"(b) example at T = {Tex}: K (branch a, bond 1, bond 2) =\n{np.round(K, 3)}\n    series K~ = {np.round(Kt, 3)}"
          f"  sum K' = {Kp:.3f}  (artanh(tanh tanh) directly: "
          f"{np.round(np.arctanh(np.tanh(K[:, 0]) * np.tanh(K[:, 1])), 3)})")
    print(f"    hsg.check_unit_g(2, 4): largest |tanh K' - brute-force correlation| over 20 random units = {chk:.1e}")
    yb = 7.0
    A, B = np.array([0.4, yb]), np.array([3.3, yb])
    order = [3, 2, 1, 0]                                   # branch 1 drawn at the top
    for M, a in zip(middles(A, B, 4, 0.21), order):
        for E, j in ((A, K[a, 0]), (B, K[a, 1])):
            ax.plot([E[0], M[0]], [E[1], M[1]], color=sign_colour(j), lw=width(j, 2.0), solid_capstyle="round", zorder=2)
        ax.plot(*M, "o", ms=5.5, mfc=SURFACE, mec=INK2, mew=1.0, zorder=3)
        note(ax, M[0], M[1] + (0.24 if M[1] > yb else -0.24), f"{a + 1}", ha="center", va="bottom" if M[1] > yb else "top",
             fontsize=6.8)
    for E in (A, B):
        ax.plot(*E, "o", ms=7, mfc=INK, mec=INK, zorder=4)
    arrow(ax, (3.65, yb), (4.85, yb), "sum over the\n4 middle spins", dy=0.2, fs=7.6)
    A2, B2 = np.array([5.2, yb]), np.array([7.0, yb])
    for h, a in zip((-0.85, -0.3, 0.3, 0.85), order):
        arc(ax, A2, B2, h, color=sign_colour(Kt[a]), lw=width(Kt[a], 2.0), solid_capstyle="round", zorder=2)
    for E in (A2, B2):
        ax.plot(*E, "o", ms=7, mfc=INK, mec=INK, zorder=4)
    arrow(ax, (7.3, yb), (8.2, yb), "add", dy=0.2, fs=7.6)
    A3, B3 = np.array([8.5, yb]), np.array([9.7, yb])
    ax.plot([A3[0], B3[0]], [yb, yb], color=sign_colour(Kp), lw=width(Kp, 2.0), solid_capstyle="round", zorder=2)
    for E in (A3, B3):
        ax.plot(*E, "o", ms=7, mfc=INK, mec=INK, zorder=4)
    note(ax, 9.1, yb + 0.25, "K′", ha="center", va="bottom", fontsize=9, color=INK)
    note(ax, 0.2, 5.0, r"two bonds in series:   $\tanh\tilde K=\tanh K_1\,\tanh K_2$" + "\n"
         r"parallel branches add:   $K'=\tilde K_1+\tilde K_2+\tilde K_3+\tilde K_4$", fontsize=8.6, color=INK)
    cols = (0.6, 2.3, 4.0, 5.9)
    yt = 4.0
    for cx, h in zip(cols, ("branch", r"$K_1$", r"$K_2$", r"$\tilde K$ (middle spin summed)")):
        note(ax, cx, yt, h, fontsize=7.8)
    ax.plot([0.5, 8.9], [yt - 0.27, yt - 0.27], color=GRID, lw=1)
    for a in range(4):
        y = yt - 0.55 - 0.48 * a
        note(ax, cols[0], y, f"{a + 1}", fontsize=8.2, color=INK)
        for cx, v in zip(cols[1:], (K[a, 0], K[a, 1], Kt[a])):
            note(ax, cx, y, f"{v:+.2f}".replace("-", "−"), fontsize=8.2, color=sign_colour(v))
    y = yt - 0.55 - 0.48 * 4
    ax.plot([0.5, 8.9], [y + 0.26, y + 0.26], color=GRID, lw=1)
    note(ax, cols[2], y - 0.02, "sum:  K′ =", fontsize=8.2, color=INK)
    note(ax, cols[3], y - 0.02, f"{Kp:+.2f}".replace("-", "−"), fontsize=8.6, color=sign_colour(Kp), fontweight="bold")
    note(ax, 0.2, 0.55, "In a branch the weaker bond sets the size, the product of the\nsigns the sign. "
         "Nothing is approximated: the middle spins touch\nonly the two end spins, so no other coupling can appear\n"
         f"(brute-force sum over the spins: difference {chk:.0e}).")

    # ---------------------------------------------------------------- (c) cubic lattice and Migdal-Kadanoff
    ax = axs[0, 2]
    canvas(ax, "(c) On a square or cubic lattice the step does not close")
    h = 0.84
    ox, oy = 0.35, 4.7
    for i in range(5):
        for j in range(5):
            if i < 4:
                ax.plot([ox + i * h, ox + (i + 1) * h], [oy + j * h] * 2, color=GREY, lw=1.6 if j % 2 == 0 else 1.0,
                        ls="-" if j % 2 == 0 else (0, (2.5, 1.6)), zorder=1)
            if j < 4:
                ax.plot([ox + i * h] * 2, [oy + j * h, oy + (j + 1) * h], color=GREY, lw=1.6 if i % 2 == 0 else 1.0,
                        ls="-" if i % 2 == 0 else (0, (2.5, 1.6)), zorder=1)
    for i in range(5):
        for j in range(5):
            keep = i % 2 == 0 and j % 2 == 0
            ax.plot(ox + i * h, oy + j * h, "o", ms=6.5 if keep else 5, mfc=INK if keep else SURFACE, mec=INK if keep else INK2,
                    mew=1.0, zorder=3)
    cx_, cy_ = ox + 2 * h, oy + 1 * h                     # a spin to be removed, with its four neighbours
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ax.plot([cx_, cx_ + dx * h], [cy_, cy_ + dy * h], color=INK, lw=2.0, zorder=2)
    ax.plot(cx_, cy_, "o", ms=6.5, mfc=SURFACE, mec=INK, mew=1.6, zorder=4)
    note(ax, ox + 2 * h, oy - 0.3, "square lattice\n(cubic: the same in 3D)", ha="center", va="top")
    arrow(ax, (4.0, oy + 2 * h), (5.3, oy + 2 * h), "move the\ninner\nchains\n(Migdal–\nKadanoff)", dy=0.2, fs=7.4)
    ox2 = 5.95
    H = 2 * h
    for i in range(3):
        for j in range(3):
            P_ = np.array([ox2 + i * H, oy + j * H])
            for d in ((1, 0), (0, 1)):
                if (d[0] and i < 2) or (d[1] and j < 2):
                    Q_ = P_ + H * np.array(d)
                    for hh in (-0.27, 0.27):
                        m = arc(ax, P_, Q_, hh, color=GREY, lw=1.3, zorder=1)
                        ax.plot(*m, "o", ms=4.2, mfc=SURFACE, mec=INK2, mew=0.9, zorder=3)
    for i in range(3):
        for j in range(3):
            ax.plot(ox2 + i * H, oy + j * H, "o", ms=6.5, mfc=INK, mec=INK, zorder=4)
    note(ax, ox2 + H, oy - 0.3, "every edge is now\na unit as in (a)", ha="center", va="top")
    note(ax, 0.1, 2.75, "Left: a spin to be removed (heavy lines) has 4 neighbours,\n6 on a cubic lattice. "
         "Summing over it couples all of them,\nalso four at a time, and the next step couples more: the list\n"
         "of couplings never closes, there is no exact recursion.")
    note(ax, 0.1, 1.3, "Migdal–Kadanoff approximation: the chains inside a block\n(dashed) are moved onto its edges. "
         "An edge then has\n2 parallel chains of 2 bonds (cubic lattice: 4 chains).")
    note(ax, 0.1, 0.2, "The lattice of this project is that unit of 4 × 2 bonds,\nrepeated. On it the step is exact.",
         color=INK, fontsize=7.9, fontweight="bold")

    # ---------------------------------------------------------------- (d) RG flow of the coupling scale
    ax = axs[1, 0]
    gens = 8 if quick else 18
    Pf = 1 << (13 if quick else 17)
    temps = (0.30, 0.50, 0.70, 0.80, 0.86, 0.88, 0.90, 0.96, 1.20, 2.00)
    print(f"\n(d) coupling scale s_n (standard deviation of K over a pool of {Pf}), reference lattice (2, 4), Gaussian bonds")
    print("    T    | s_0, s_2, s_4, ...")
    nn = np.arange(gens + 1)
    for k, T in enumerate(temps):
        s = flow_scale(T, (2, 4), Pf, gens, [71, k])
        print(f"   {T:5.2f} | " + " ".join(f"{v:9.3g}" for v in s[::2]))
        near = abs(T - TC) < 0.005
        c = INK if near else (BLUE if T < TC else ORANGE)
        ok = s > 2e-3
        ax.plot(nn[ok], s[ok], color=c, lw=1.9 if near else 1.5, zorder=3)
        if k == 0:
            flow_ref = s[gens - 8]
        if s[-1] > 0.02:
            ax.text(gens + 0.25, s[-1], f"T = {T:.2f}" + (" ≈ T_c" if near else ""), fontsize=7.4, va="center",
                    color=INK if near else INK2)
        else:
            j = int(np.argmax(s < 0.02))                      # first generation below the lower edge
            ne = j - 1 + np.log(s[j - 1] / 0.02) / np.log(s[j - 1] / max(s[j], 1e-300))
            ax.text(ne - 0.3, 0.02, f"T = {T:.2f}", fontsize=7.4, va="center", ha="right", color=INK2)
    s2 = flow_scale(0.1, (2, 2), Pf, gens, [71, 99])
    print(f"   lattice (2, 2), T = 0.10 | " + " ".join(f"{v:9.3g}" for v in s2[::2]))
    ok = s2 > 2e-3
    ax.plot(nn[ok], s2[ok], color=GREY, lw=1.5, ls=(0, (4, 2)), zorder=2)
    ax.set_yscale("log")
    ax.set_ylim(0.012, 900)
    ax.set_xlim(0, gens + 3.7)
    ax.set_xticks(range(0, gens + 1, 2))
    ax.set_xlabel("RG steps n   (block length 2ⁿ bonds)")
    ax.set_ylabel("typical size of the block coupling, sₙ")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("(d) RG flow: the coupling of a block as the block grows")
    g = np.array([gens - 8.0, gens - 3.0])
    ax.plot(g, 1.7 * flow_ref * 2 ** (0.255 * (g - g[0])), color=INK2, lw=1.0, ls=":")
    L2 = plt.Line2D
    hd = [L2([], [], color=BLUE, lw=1.6, label="T < 0.88, spin-glass phase: grows without bound"),
          L2([], [], color=INK2, lw=1.0, ls=":", label="growth by 2^0.255 per step (stiffness exponent)"),
          L2([], [], color=INK, lw=1.9, label="T = 0.88, close to the critical temperature"),
          L2([], [], color=ORANGE, lw=1.6, label="T > 0.88, paramagnet: shrinks to zero, the end spins decouple"),
          L2([], [], color=GREY, lw=1.5, ls=(0, (4, 2)), label="2D lattice (unit of 2 × 2 bonds) at T = 0.1: shrinks at every T")]
    ax.legend(handles=hd, loc="upper left", fontsize=7.4, handlelength=2.2, borderaxespad=0.2, labelcolor=INK2)

    # ---------------------------------------------------------------- (e), (f) block couplings across the window
    shown = (4, 6, 8) if quick else (6, 10, 14, 18)
    N = 201 if quick else 801
    P = 1 << (12 if quick else 15)
    x = np.linspace(-1, 1, N)
    T = T0 * (1 + EPS * x)
    cnt = Counter(N, shown, keep=3, node=N // 2)
    hsg.pool_columns_g([72, 0], P, max(shown), T, cnt, 200)
    print(f"\n(e, f) pool {P}, {N} inputs, T = {T0} (1 + {EPS} x), seed [72, 0]; shown: pool members 0 (coloured), 1, 2 (grey)")
    print("    n | length | s_n at T0 | sign changes per coupling in the window (mean over the pool) | of member 0")
    for g in sorted(cnt.cnt):
        if g in shown:
            k0 = cnt.keep[g][:, 0] > 0
            print(f"   {g:2d} | {2 ** g:7d} | {cnt.s[g]:8.2f} | {cnt.cnt[g].mean():8.3f} | {int((k0[1:] != k0[:-1]).sum())}")
    for ax, feat in ((axs[1, 1], False), (axs[1, 2], True)):
        for row, g in enumerate(shown[::-1]):
            Kg = cnt.keep[g]
            f = (lambda k: 0.4 * np.tanh(k)) if feat else (lambda k: np.clip(k / cnt.s[g] * 0.115, -0.47, 0.47))
            ax.axhline(row, color=GRID, lw=0.9, zorder=1)
            for m in (2, 1):
                ax.plot(x, row + f(Kg[:, m]), color=GREY, lw=0.8, alpha=0.75, zorder=2)
            y = row + f(Kg[:, 0])
            pos = Kg[:, 0] > 0
            edge = np.r_[False, pos[1:] != pos[:-1]]
            ax.plot(x, np.where(pos | edge, y, np.nan), color=BLUE, lw=1.7, zorder=3)
            ax.plot(x, np.where(~pos | edge, y, np.nan), color=ORANGE, lw=1.7, zorder=3)
        ax.set_yticks(range(len(shown)))
        ax.set_yticklabels([f"n = {g}\nlength {2 ** g}\nZ = {cnt.cnt[g].mean():.2g}" for g in shown[::-1]], fontsize=7.6)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(shown) + 0.02)
        ax.set_xlim(-1, 1)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(f"input x   (temperature T = {T0} (1 + {EPS} x): from {T0 * (1 - EPS):.2f} to {T0 * (1 + EPS):.2f})")
    axs[1, 1].set_title("(e) The coupling of one block against temperature, K / sₙ")
    axs[1, 2].set_title("(f) What the read-out gets from each block: tanh K")
    note(axs[1, 1], -0.98, len(shown) - 0.2, "blue: K > 0 (end spins parallel)   orange: K < 0 (antiparallel)   grey: two other blocks\n"
         "Z: sign changes per block in the window, mean over all blocks", fontsize=7.2)
    note(axs[1, 2], -0.98, len(shown) - 0.2, "the same blocks; in every row the curve runs between −1 and +1\n"
         "each sign change of K is one step of the feature", fontsize=7.2)

    # ---------------------------------------------------------------- printed: small blocks, wide temperature range
    if not quick:
        Nw, Pw, dw = 400, 1 << 16, 10
        Tw = np.linspace(0.35 * TC, 0.70 * TC, Nw)
        cw = Counter(Nw, (), node=None)
        hsg.pool_columns_g([73, 0], Pw, dw, Tw, cw, 100)
        print(f"\nSign changes of a block coupling between T = 0.35 T_c and 0.70 T_c (T_c = {TC}; {Nw} temperatures, pool {Pw}, "
              "seed [73, 0]), reference lattice")
        print("    n | length | mean number per block | fraction of blocks with at least one")
        for g in range(1, dw + 1):
            print(f"   {g:2d} | {2 ** g:6d} | {cw.cnt[g].mean():8.3f} | {np.mean(cw.cnt[g] > 0):.3f}")
        print("   For comparison (cubic lattice, L = 12, same range of T / T_c, another definition: crossings between eight\n"
              "   boundary conditions): 0.33 dominant crossings per sample, 0.86 with all pairs of weight > 0.05\n"
              "   (Wang, Machta, Katzgraber, Phys. Rev. B 92, 094410 (2015), arXiv:1505.06222).")

    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=170)
    print(f"\nfigure written to {out}.png/.pdf  [{time.time() - t0:.0f} s]")
