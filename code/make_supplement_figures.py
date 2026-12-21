"""Fig. S1 of the Supplemental Material: pools against exact blocks.

Reads ../results:
    legendre_capacity_exact_vs_pool.npz, legendre_capacity_large_pool.npz   panels (a)-(c)
    exact_vs_pool.npz                                                        panel (d)
    exact_vs_pool_models.npz                                                 panel (e)
Writes ../figures/figS1.pdf and prints the exact and pool capacities shown in the figure, with
standard errors (../results/make_supplement_figures_log.txt). Fig. S2 is drawn by
input_error_thresholds.py.

Run from this folder:
    python make_supplement_figures.py
    python make_supplement_figures.py --png DIR     (also a PNG preview)
"""
import sys

import numpy as np

import make_figures as pf                                          # style, colours (sets the LaTeX path)
import matplotlib.pyplot as plt

RES = "../results"
FIG = "../figures"


def mean_se(a, axis=0):
    a = np.asarray(a, dtype=float)
    return a.mean(axis=axis), a.std(axis=axis, ddof=1) / np.sqrt(a.shape[axis])


# ----------------------------------------------------------------------------------------------
# 1. Exact blocks against the pool
# ----------------------------------------------------------------------------------------------
def exact_data():
    leg = np.load(f"{RES}/legendre_capacity_exact_vs_pool.npz")
    leg_large = np.load(f"{RES}/legendre_capacity_large_pool.npz")
    out = {}
    for w, deep in (("W1", 6), ("W2", 7)):
        ex = [mean_se(leg[f"tree_caps_{w}_{n}"].sum(axis=1)) for n in range(1, deep + 1)]
        groups = [leg[f"tree_caps_{w}_{n}"].shape[0] for n in range(1, deep + 1)]
        pools = {P: mean_se(leg[f"pool_caps_{w}_{P}"].sum(axis=2)) for P in (64, 512, 4096, 32768, 262144)}
        nseed = {P: leg[f"pool_caps_{w}_{P}"].shape[0] for P in pools}
        if w == "W2":                                                # eight seeds of the largest pool
            pools[262144] = mean_se(leg_large["caps"].sum(axis=2))
            nseed[262144] = leg_large["caps"].shape[0]
        out[w] = dict(exact=np.array(ex), groups=groups, pools=pools, nseed=nseed, deep=deep)
    out["exp"] = {k: leg[k] for k in ("zeta_tree", "zeta_tree_se", "y_tree", "y_tree_se", "zeta_pool", "y_pool")}
    models = np.load(f"{RES}/exact_vs_pool_models.npz")
    out["models"] = {}
    for name in ("pmJ", "d4", "b3", "b3pmJ", "d26"):
        e, es = mean_se(models[f"exact_{name}"], axis=1)                 # (level, s)
        cp = models[f"pool_{name}"]                                      # (level, 4 groups of 64 features per pool, s)
        p, ps_groups = mean_se(cp, axis=1)
        # Members of one pool share ancestors, so the pool is the independent unit: the groups are
        # averaged within each pool and the standard error is taken over the pools (see stored_checks.py).
        # ps_groups is the spread over all groups, as used in exact_vs_pool_models_base.py and exact_vs_pool_models.py.
        npool = cp.shape[1] // 4
        ps = mean_se(cp.reshape(cp.shape[0], npool, 4, cp.shape[2]).mean(axis=2), axis=1)[1]
        out["models"][name] = dict(e=e, es=es, p=p, ps=ps, ps_groups=ps_groups, npool=npool,
                                   ngroups=(models[f"exact_{name}"].shape[1], models[f"pool_{name}"].shape[1]))
    return out


MODELS = {  # name: (lattice, bonds, b * p, T0)
    "pmJ": (r"$(2,4)$", r"$\pm1$", 8, 0.387), "d4": (r"$(2,8)$", "Gaussian", 16, 0.710),
    "b3": (r"$(3,9)$", "Gaussian", 27, 0.234), "b3pmJ": (r"$(3,9)$", r"$\pm1$", 27, 0.340),
    "d26": (r"$(2,3)$", "Gaussian", 6, 0.100)}


def print_exact_comparison(D):
    """Exact blocks against pools at shallow depth, the numbers behind panels (a), (b) and (e)."""
    print("=== exact blocks against pools ===")
    for w, T0, eps in (("W1", 0.3, 0.3), ("W2", 0.4, 0.5)):
        d = D[w]
        ex, exs = d["exact"][:, 0], d["exact"][:, 1]
        pl, pls = d["pools"][32768][0][:d["deep"]], d["pools"][32768][1][:d["deep"]]
        rel = pl / ex - 1.0
        z = np.abs(pl - ex) / np.hypot(exs, pls)
        print(f"reference lattice, window {w} (T0 = {T0}, eps = {eps}): exact, pool 32768, relative difference, |difference| / combined s.e.")
        for n in range(d["deep"]):
            print(f"   n = {n + 1}: {ex[n]:6.2f} ± {exs[n]:.2f} ({d['groups'][n]} groups) | {pl[n]:6.2f} ± {pls[n]:.2f} | {rel[n]:+.3f} | {z[n]:.2f}")
    for name, (lat, bonds, bp, T0) in MODELS.items():
        m = D["models"][name]
        L = m["e"].shape[0]
        rel = m["p"] / m["e"] - 1.0
        z = np.abs(m["p"] - m["e"]) / np.hypot(m["es"], m["ps"])
        big = m["e"][:, 0] >= 1.0                                   # levels where the exact capacity is at least 1 (s = 0.05)
        print(f"{name}: levels 1..{L}, groups exact/pool {m['ngroups']}, pool s.e. over {m['npool']} pools; s = 0.05: exact, pool, relative difference, z")
        for n in range(L):
            print(f"   n = {n + 1}: {m['e'][n, 0]:6.3f} ± {m['es'][n, 0]:.3f} | {m['p'][n, 0]:6.3f} ± {m['ps'][n, 0]:.3f} | {rel[n, 0]:+.3f} | {z[n, 0]:.2f}"
                  f"   || s = 0.2: {m['e'][n, 1]:6.3f} ± {m['es'][n, 1]:.3f} | {m['p'][n, 1]:6.3f} ± {m['ps'][n, 1]:.3f} | {rel[n, 1]:+.3f} | {z[n, 1]:.2f}")
        print(f"   largest |relative difference| over levels with exact C >= 1 at s = 0.05: {np.abs(rel[big, 0]).max():.3f}; largest z over all levels and both s: {z.max():.2f}")


def figure_exact(D, png):
    pf.style()
    fig = plt.figure(figsize=(pf.W2, 5.7), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.45])
    axs = np.empty((2, 2), dtype=object)
    for row, col in [(0, 0), (0, 1), (1, 0)]:
        axs[row, col] = fig.add_subplot(grid[row, col])
    ratios = grid[1, 1].subgridspec(2, 1)
    reference_ax = fig.add_subplot(ratios[0])
    axs[1, 1] = fig.add_subplot(ratios[1])
    n14 = np.arange(1, 15)
    for ax, w, lab, letter in ((axs[0, 0], "W2", r"$T_0=0.4$, $\varepsilon=0.5$", "a"), (axs[0, 1], "W1", r"$T_0=0.3$, $\varepsilon=0.3$", "b")):
        d = D[w]
        for P, col, ls in ((512, pf.RAMP[0], "-"), (4096, pf.RAMP[1], "-"), (32768, pf.RAMP[3], "-"), (262144, pf.ORANGE, pf.DASH)):
            m, s = d["pools"][P]
            ax.plot(n14, m, color=col, ls=ls, lw=1.0, label=rf"pool, $P={P}$" + (rf" ({d['nseed'][P]} seeds)" if d["nseed"][P] != 8 else ""))
            ax.fill_between(n14, m - s, m + s, color=col, alpha=0.18, lw=0)
        ne = np.arange(1, d["deep"] + 1)
        ax.errorbar(ne, d["exact"][:, 0], yerr=d["exact"][:, 1], fmt="o", color=pf.INK, ms=3.4, mfc="white", mew=0.9, elinewidth=0.8,
                    capsize=1.5, zorder=5, label="exact blocks")
        ax.axhline(64, color=pf.GREY, lw=0.6, ls=pf.DOT)
        pf.note(ax, 1.0, 66.5, r"$M=64$")
        ax.set_xlim(0.5, 14.5); ax.set_ylim(0, 72)
        ax.set_xticks(range(2, 15, 2))
        ax.set_xlabel(r"generation $n$"); ax.set_ylabel(r"capacity (polynomial targets)")
        pf.tag(ax, letter, lab)
        ax.legend(loc="lower right")
    ax = axs[1, 0]
    e = D["exp"]
    st = np.arange(1, 9)
    ax.plot(st, e["zeta_pool"][:8], color=pf.BLUE, label=r"$\zeta_n$, pool")
    ax.errorbar(st, e["zeta_tree"], yerr=e["zeta_tree_se"], fmt="o", color=pf.BLUE, ms=3.4, mfc="white", mew=0.9, elinewidth=0.8, capsize=1.5,
                label=r"$\zeta_n$, exact blocks")
    ax.plot(st, e["y_pool"][:8], color=pf.ORANGE, label=r"$\theta_n$, pool")
    ax.errorbar(st, e["y_tree"], yerr=e["y_tree_se"], fmt="s", color=pf.ORANGE, ms=3.2, mfc="white", mew=0.9, elinewidth=0.8, capsize=1.5,
                label=r"$\theta_n$, exact blocks")
    ax.axhline(0.7448, color=pf.BLUE, lw=0.6, ls=pf.DASH); ax.axhline(0.25519, color=pf.ORANGE, lw=0.6, ls=pf.DASH)
    ax.set_xlim(0.5, 8.5); ax.set_ylim(0.15, 0.9)
    ax.set_xlabel(r"step $n\to n+1$"); ax.set_ylabel(r"exponent per generation")
    pf.tag(ax, "c", r"$(2,4)$, Gaussian bonds, $T=0.3$")
    ax.legend(loc="center right", ncol=2, bbox_to_anchor=(1.0, 0.56))
    with np.load(f"{RES}/exact_vs_pool.npz") as data:
        exact, exact_se = mean_se(data["exact"])
        pool, pool_se = mean_se(data["shallow"])
        ratio = pool / exact
        error = ratio * np.hypot(exact_se / exact, pool_se / pool)
        for j, noise in enumerate(data["noise"]):
            reference_ax.errorbar(np.arange(1, 6) + .08*(j-2), ratio[:, j],
                                  yerr=error[:, j], fmt=pf.MARK[j], color=pf.RAMP[j],
                                  ms=3, lw=.7, capsize=1.2, label=f"{noise:g}")
    reference_ax.axhspan(.9, 1.1, color=pf.GRID, lw=0, zorder=0)
    reference_ax.axhline(1, color=pf.GREY, lw=.6)
    reference_ax.set(xticks=range(1, 6), ylabel=r"$C_{\rm pool}/C_{\rm ex}$")
    reference_ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(.5, 1.0))
    reference_ax.set_title(r"(d)  Reference model, read-out noise $s$", pad=16)
    ax = axs[1, 1]
    ax.axhspan(0.9, 1.1, color=pf.GRID, lw=0)
    ax.axhline(1.0, color=pf.GREY, lw=0.6)
    lab = {"pmJ": r"$(2,4)$, $\pm1$", "d4": r"$(2,8)$", "b3": r"$(3,9)$", "b3pmJ": r"$(3,9)$, $\pm1$", "d26": r"$(2,3)$"}
    cols = [pf.BLUE, pf.ORANGE, pf.AQUA, pf.YELLOW, pf.MAGENTA]
    for j, name in enumerate(MODELS):
        m = D["models"][name]
        ok = m["e"][:, 0] >= 1.0
        lev = np.arange(1, m["e"].shape[0] + 1)[ok]
        r = (m["p"] / m["e"])[ok, 0]
        rs = r * np.hypot(m["es"][ok, 0] / m["e"][ok, 0], m["ps"][ok, 0] / m["p"][ok, 0])
        ax.errorbar(lev + 0.09 * (j - 2), r, yerr=rs, fmt=pf.MARK[j], ls="-", lw=0.6, color=cols[j], ms=3.2, elinewidth=0.7, capsize=1.3, label=lab[name])
    ax.set_xlim(0.5, 8.5); ax.set_ylim(0.78, 1.28)
    ax.set_xlabel(r"generation $n$"); ax.set_ylabel(r"$C_{\rm pool}/C_{\rm ex}$")
    pf.tag(ax, "e", r"other models, $s=0.05$")
    ax.legend(loc="upper center", ncol=3)
    fig.savefig(f"{FIG}/figS1.pdf")
    if png:
        fig.savefig(f"{png}/figS1.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
    D = exact_data()
    print_exact_comparison(D)
    figure_exact(D, png)
    print("\nwritten: ../figures/figS1.pdf")
