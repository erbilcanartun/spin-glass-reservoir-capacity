"""Checks on stored arrays: standard errors with the pool as unit, the half-maximum generations and
the count closure. Stored arrays only. Sections:
 A. Exact blocks against pools on the five other models (exact_vs_pool_models_base.py,
    exact_vs_pool_models.py): the standard error of the pool side with the pool as the independent
    unit. Those scripts treat the four groups of 64 features of one pool as independent samples
    (16 and 32 groups); members of one pool share ancestors, so here the groups are first averaged
    within each pool and the standard error is taken across the 4 (exact_vs_pool_models_base) and
    8 (exact_vs_pool_models) pools. The exact blocks are independent, their standard error over
    groups is unchanged. The tolerances of those scripts, max(10 %, 2 combined s.e.) and
    max(15 %, 3.5 combined s.e.), are applied again with the combined standard error over pools.
 B. The rising half-maximum of the capacity with a common input error (input_error.npz): the number
    of sign changes Z of the two generations that bracket it (M = 1024, s = 0.2).
 C. Sensitivity of the step-resolved crossing prediction to its count closure: the Poisson weights
    of the number of other sign changes on a feature are replaced by the measured size-biased
    distribution of counts, P(j other) = (j + 1) P(D = j + 1) / <D>, counts from the pools of
    capacity_comparison.py, everything else as in hsg.CrossingSpectrum.capacity_steps (centre=False).
    Compared with the capacities measured on the other pools of capacity_second_pools.py, for
    1 <= Z < 5, Kbar >= 10, measured C >= 10.
Reads ../results/exact_vs_pool_models_base.npz, exact_vs_pool_models.npz, input_error.npz,
capacity_comparison.npz, capacity_second_pools.npz, crossing_statistics.npz and
crossing_statistics_T0.5.npz. Run from this folder:
    python stored_checks.py
The output is printed and written to ../results/stored_checks_log.txt.
"""
import sys
import numpy as np
import hsg

RES = "../results"


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")

    def write(self, s):
        sys.__stdout__.write(s)
        self.f.write(s)

    def flush(self):
        sys.__stdout__.flush()
        self.f.flush()


def se(a, axis):
    return a.std(axis=axis, ddof=1) / np.sqrt(a.shape[axis])


def section_a():
    print("A. Exact blocks against pools: standard error of the pool side over groups of features and over pools")
    names = ("pmJ", "d4", "b3", "b3pmJ", "d26")
    were_out = [("d4", 3, 0), ("d4", 3, 1), ("d26", 2, 1), ("d26", 5, 0)]            # as in exact_vs_pool_models.py
    for tag, npool in (("exact_vs_pool_models_base", 4), ("exact_vs_pool_models", 8)):
        R = np.load(f"{RES}/{tag}.npz")
        n_reg = n_new = n_wide_reg = n_wide_new = ntot = 0
        inside = {}
        print(f"\n   {tag}: {npool} pools, 4 groups of 64 features each; level | s = 0.05: exact ± s.e., pool, s.e. groups -> s.e. pools,"
              " |difference| / combined s.e. (groups -> pools) | s = 0.2: the same")
        for name in names:
            ct, cp = R[f"exact_{name}"], R[f"pool_{name}"]                             # (level, groups, s)
            assert cp.shape[1] == 4 * npool
            mt, st = ct.mean(axis=1), se(ct, 1)
            mp, sg = cp.mean(axis=1), se(cp, 1)
            sp = se(cp.reshape(cp.shape[0], npool, 4, cp.shape[2]).mean(axis=2), 1)    # pools as the unit
            d = np.abs(mt - mp)
            cs_reg, cs_new = np.hypot(st, sg), np.hypot(st, sp)
            bad_reg, bad_new = d > np.maximum(0.10 * mt, 2.0 * cs_reg), d > np.maximum(0.10 * mt, 2.0 * cs_new)
            wide_reg, wide_new = d > np.maximum(0.15 * mt, 3.5 * cs_reg), d > np.maximum(0.15 * mt, 3.5 * cs_new)
            n_reg += int(bad_reg.sum()); n_new += int(bad_new.sum()); ntot += bad_reg.size
            n_wide_reg += int(wide_reg.sum()); n_wide_new += int(wide_new.sum())
            print(f"   {name}:")
            for lev in range(ct.shape[0]):
                print(f"     {lev + 1:2d} | " + " | ".join(
                    f"{mt[lev, j]:7.3f} ± {st[lev, j]:.3f}  {mp[lev, j]:7.3f}  {sg[lev, j]:.3f} -> {sp[lev, j]:.3f}  "
                    f"{d[lev, j] / cs_reg[lev, j]:4.2f} -> {d[lev, j] / cs_new[lev, j]:4.2f} "
                    f"{'OUT' if bad_reg[lev, j] else '   '} -> {'OUT' if bad_new[lev, j] else '   '}" for j in range(2)))
            for (nm, lev, j) in were_out:
                if nm == name:
                    inside[nm, lev, j] = not bool(bad_new[lev - 1, j])
            ratio = sp / sg
            print(f"     s.e. pools / s.e. groups over levels and both s: {ratio.min():.2f} to {ratio.max():.2f}, median {np.median(ratio):.2f};"
                  f" largest |difference| / combined s.e.: {np.max(d / cs_reg):.2f} -> {np.max(d / cs_new):.2f}")
        print(f"   {tag}: {ntot} comparisons; outside max(10 %, 2 combined s.e.): {n_reg} (groups as unit) -> {n_new} (pools as unit);"
              f" outside max(15 %, 3.5 combined s.e.): {n_wide_reg} -> {n_wide_new}")
        if tag == "exact_vs_pool_models":
            print(f"   exact_vs_pool_models: the four comparisons outside in exact_vs_pool_models_base, inside here with pools as unit: {inside}")


def section_b():
    print("\nB. Rising half-maximum with a common input error: sign changes per feature at the bracketing generations")
    R = np.load(f"{RES}/input_error.npz")
    eps, Ms, sv, rs, gens, Z = R["eps"], R["Ms"], R["s_values"], R["rs"], R["gens"], R["Z"]
    edges = R["edges"]                                           # (kind, eps, r, M, s, rise/fall, measured/predicted)
    js, jM = int(np.argmin(abs(sv - 0.2))), int(np.argmax(Ms))
    for je, e in enumerate(eps):
        for jr, r in enumerate(rs):
            g = edges[0, je, jr, jM, js, 0, 0]
            if not np.isfinite(g):
                continue
            lo, hi = int(np.floor(g)), int(np.floor(g)) + 1
            zlo, zhi = (float(Z[je, np.where(gens == n)[0][0]]) if n in gens else np.nan for n in (lo, hi))
            print(f"   eps = {e:g}, M = {Ms[jM]}, s = {sv[js]:g}, r = {r:g}: half-maximum at generation {g:.2f}; Z at generations {lo} and {hi}: {zlo:.2f} and {zhi:.2f}")


def capacity_counts(sp, counts, M, s, iters=800):
    """hsg.CrossingSpectrum.capacity_steps(centre=False) with the Poisson weights of the number of other
    sign changes replaced by the size-biased distribution of the measured counts (per feature, in the window)."""
    hist = np.bincount(counts.ravel())
    j = np.arange(len(hist) - 1)
    pj = (j + 1) * hist[1:] / counts.sum()
    a_reg = s * s / M
    k = sp.k
    wk = np.zeros_like(k)
    dl = np.diff(np.log(k)); wk[1:] += 0.5 * k[1:] * dl; wk[:-1] += 0.5 * k[:-1] * dl
    nodew = sp.w * sp.nu / np.sum(sp.w * sp.nu)
    P = sp.step_P * sp.mu[:, None, None]
    th = np.full(sp.step_w.shape, 1e-3)
    for _ in range(iters):
        thbar = float(np.sum(nodew[:, None] * sp.step_w * th))
        g = np.sum(pj[None, None, :] / (1.0 + th[:, :, None] + j[None, None, :] * thbar), axis=2)
        w = sp.nu[:, None] * np.sum((sp.step_w * g)[:, :, None] * P, axis=1)
        den = w + a_reg
        new = (np.sum(P / den[:, None, :] * wk[None, None, :], axis=2) + P[:, :, 0] / den[:, None, 0] * k[0]) / (np.pi * M)
        if np.max(np.abs(new - th) / (new + 1e-12)) < 1e-7:
            break
        th = 0.5 * th + 0.5 * new
    else:
        raise RuntimeError("iteration did not converge")
    f = w / (w + a_reg)
    return float(np.sum(sp.w * (np.sum(f * wk[None, :], axis=1) + f[:, 0] * k[0])) / np.pi)


def section_c():
    print("\nC. Count closure of the step-resolved crossing prediction: Poisson weights against the measured size-biased counts")
    print("   domain 1 <= Z < 5, Kbar >= 10, measured C >= 10; counts from the pools of capacity_comparison.py, capacities measured on the pools of capacity_second_pools.py")
    C = np.load(f"{RES}/capacity_comparison.npz"); T = np.load(f"{RES}/capacity_second_pools.npz")
    assert np.array_equal(C["eps"], T["eps"]) and np.array_equal(C["Ms"], T["Ms"]) and np.array_equal(C["s_values"], T["s_values"])
    for tag, fn in (("T0.3", "crossing_statistics.npz"), ("T0.5", "crossing_statistics_T0.5.npz")):
        A = np.load(f"{RES}/{fn}")
        xg, wg, quant = A["xg"], A["wg"], A["quant"]
        pK0 = A["pK0"].mean(axis=0); nu0 = (A["pK0"] * A["absa"]).mean(axis=0)[:, 3]; sign = 1.0 - 2.0 * A["flip"].mean(axis=0)
        counts, crossing, meas, Z, Kbar = C[f"counts_{tag}"], C[f"printed_{tag}"], T[f"meas_{tag}"], C[f"Z_{tag}"], C[f"Kbar_{tag}"]
        fano = C[f"fano_{tag}"]
        err, chk = [], []
        for ie, g in zip(*np.where((Z >= 1) & (Z < 5) & (Kbar[None, :] >= 10))):
            eps = C["eps"][ie]
            nodes = [(wg[m], 0.5, pK0[g, 7 * ie + m], quant[g, 7 * ie + m] * eps / (1.0 + eps * xg[m])) for m in range(7)]
            gk = max(g, 13)
            sp = hsg.CrossingSpectrum(nodes, kernel=(nu0[gk] * A["deltas"], sign[gk]))
            for im, js in zip(*np.where(meas[ie, g] >= 10)):
                M, s = int(C["Ms"][im]), float(C["s_values"][js])
                if not chk:                                          # the stored prediction is reproduced
                    chk.append(abs(sp.capacity_steps(M, s, centre=False) / crossing[ie, g, im, js] - 1.0))
                err.append([crossing[ie, g, im, js] / meas[ie, g, im, js] - 1.0, capacity_counts(sp, counts[:, ie, g], M, s) / meas[ie, g, im, js] - 1.0])
        e = 100 * np.array(err)
        sel = (Z >= 1) & (Z < 5) & (Kbar[None, :] >= 10)
        print(f"   {tag}: {len(e)} settings; Fano factor of the counts in the domain {fano[sel].min():.2f} to {fano[sel].max():.2f};"
              f" r.m.s. relative error {np.sqrt(np.mean(e[:, 0] ** 2)):.2f} % (Poisson) -> {np.sqrt(np.mean(e[:, 1] ** 2)):.2f} % (measured counts);"
              f" mean signed {e[:, 0].mean():+.2f} % -> {e[:, 1].mean():+.2f} %; largest {np.abs(e[:, 0]).max():.2f} % -> {np.abs(e[:, 1]).max():.2f} %"
              f"   [stored prediction reproduced to {chk[0]:.1e}]")


if __name__ == "__main__":
    sys.stdout = Tee(f"{RES}/stored_checks_log.txt")
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    section_a()
    section_b()
    section_c()
