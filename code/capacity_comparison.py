"""Capacity measured on pools independent of the calibration, compared with the crossing prediction
and with the sharp-step closed forms; count statistics of the sign changes; grid refinement.

Measurement. Pools of P = 32768 couplings (hsg.pool_columns), generations 1..24, temperature windows
T = T0 (1 + eps x) with eps = 0.03, 0.1, 0.3 on N = 8192 uniform input midpoints x. The features
f = tanh K of the first 1024 pool members are split into disjoint blocks of M = 64, 256, 1024; the
capacity C = tr[G (G + s^2)^-1], with G the centred covariance of a block and read-out noise
s = 0.05, 0.1, 0.2, 0.4, 0.8, is averaged over the blocks of a pool. Seeds [91, temperature index,
window index, P, seed]: six pools (seeds 0..5) per window at T0 = 0.3, three (seeds 0..2) at
T0 = 0.5. The sign changes of every feature are counted on the grid.

Prediction, from crossing_statistics.npz and crossing_statistics_T0.5.npz only (pools of 2^20
couplings with other seeds; nothing is fitted to a capacity). Array keys of the output:
 printed_*  the crossing prediction, hsg.CrossingSpectrum(nodes, kernel=measured sign kernel of the
            generation, that of generation 14 for n < 14).capacity_steps(centre=False);
 poisson_*  the same with the Poisson sign kernel;
 closed_*   the closed form C^2 s^2 (M - C + s^2 Z) = Z (M - C)^2 with Z = Z_eff (hsg.capacity_closed),
            which keeps the low-wave-number cutoff of a Poisson train of sharp steps and respects the
            bound M / (1 + s^2);
 psi_*      the sharp-step estimate M Psi(Z_eff / (M s^2)) (spectrum 4 nu / k^2 at all wave numbers),
            an upper envelope;
 rho_*      the sharpness ratio rho = (0.66 / Kbar_n) max{1, [(M - C) / (s^2 Z)]^(1/2)}
            (hsg.sharpness_ratio, a predicted quantity): the step width in units of the smaller of
            the step spacing and the shortest wavelength captured.

Comparisons. Band of agreement max(6 % of C_meas, 2 s.e., 0.5), s.e. from the spread between pools.
 The crossing prediction on the domain Kbar_n >= 10, 1 <= Z <= N/20 (Z from the Kac-Rice rate),
 measured C >= 10, all eps, M, s (dom_printed_*).
 The closed form on its sharp-step domain Kbar_n >= 10, 10 <= Z <= N/20, rho <= 0.05, measured
 C >= 5 (dom_closed_*), and, both temperatures together, on the settings of that domain with
 C_closed <= 0.8 M / (1 + s^2), away from saturation.
 Further variants, domains and bins of rho and Z for comparison.
 Each comparison prints the number of settings outside the band and the r.m.s., mean signed and
 largest relative deviation; the summary states whether every setting lies inside the band with an
 r.m.s. relative deviation of at most 4 % (and at least 40 settings away from saturation).
Count statistics. Variance over mean F of the number of sign changes per feature over the 1024
 features of a pool, for every window and generation with Kbar_n >= 10 and Z <= N/20; mean and
 standard error over the pools. At T0 = 0.3: the mean of F over the entries with 0.3 <= Z <= 100
 and the number of these entries with F < 1.
Grid refinement. At n = 24, eps = 0.3 the grid of 8192 inputs resolves about nine tenths of the sign
 changes. The pools [91, 0, 2, P, 0..2] (T0 = 0.3, eps = 0.3) are evaluated again on grids of 16384
 and 32768 inputs (same couplings and wiring).

Run from this folder (after crossing_statistics.py for T0 = 0.3 and 0.5):
    python capacity_comparison.py | tee ../results/capacity_comparison_log.txt
About 80 minutes with 9 worker processes. Output: ../results/capacity_comparison.npz.
Reduced run (seeds [991, ...], pool 4096, grid 512, two pools per temperature, output to the given
folder):
    python capacity_comparison.py dry <output folder>
"""
import sys
import time
from multiprocessing import Pool
import numpy as np
import hsg

DEPTH, N0, P = 24, 8192, 32768
EPS = (0.03, 0.1, 0.3)
MS = (64, 256, 1024)
MMAX = 1024
S_VALUES = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
RUNS = [dict(T0=0.3, kernel="../results/crossing_statistics.npz", seeds=(0, 1, 2, 3, 4, 5)),
        dict(T0=0.5, kernel="../results/crossing_statistics_T0.5.npz", seeds=(0, 1, 2))]
FINE = dict(ir=0, ie=2, seeds=(0, 1, 2), grids=(16384, 32768))      # grid refinement
WORKERS = 9
RHO_MAX, Z_MIN_CLOSED = 0.05, 10.0
DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
LABEL, OUT = (991, sys.argv[2]) if DRY else (91, "../results")
if DRY:
    N0, P = 512, 4096
    RUNS[0]["seeds"], RUNS[1]["seeds"] = (0, 1), (0, 1)
    FINE = dict(ir=0, ie=2, seeds=(0, 1), grids=(1024, 2048))


def cap_task(args):
    ir, ie, seed, N = args
    T0, eps = RUNS[ir]["T0"], EPS[ie]
    x = -1.0 + (2.0 * np.arange(N) + 1.0) / N
    S = np.zeros((DEPTH, MMAX, MMAX)); m1 = np.zeros((DEPTH, MMAX)); cross = np.zeros((DEPTH, MMAX))
    last = [None] * DEPTH

    def visit(g, i, K):
        f = np.tanh(K[:, :MMAX])
        S[g - 1] += f.T @ f; m1[g - 1] += f.sum(axis=0)
        sg = np.signbit(K[:, :MMAX])
        if last[g - 1] is not None:
            cross[g - 1] += sg[0] != last[g - 1]
        cross[g - 1] += np.sum(sg[1:] != sg[:-1], axis=0)
        last[g - 1] = sg[-1].copy()

    hsg.pool_columns([LABEL, ir, ie, P, seed], P, DEPTH, T0 * (1.0 + eps * x), visit, max(1, 2_000_000 // P))
    caps = np.zeros((DEPTH, len(MS), len(S_VALUES))); bound = np.zeros_like(caps)
    for g in range(DEPTH):
        cov = S[g] / N - np.outer(m1[g] / N, m1[g] / N)
        var = np.diag(cov)
        for iM, M in enumerate(MS):
            c = np.zeros(len(S_VALUES)); b = np.zeros(len(S_VALUES))
            for j in range(MMAX // M):
                ev = np.maximum(np.linalg.eigvalsh(cov[j * M:(j + 1) * M, j * M:(j + 1) * M]), 0.0)
                c += [np.sum(ev / (ev + s * s)) for s in S_VALUES]
                v = var[j * M:(j + 1) * M].mean()
                b += [M * v / (v + s * s) for s in S_VALUES]
            caps[g, iM] = c / (MMAX // M); bound[g, iM] = b / (MMAX // M)
    return caps, cross.astype(np.int32), bound


def predict_task(args):
    ir, ie, g = args
    A = np.load(RUNS[ir]["kernel"])
    xg, wg = A["xg"], A["wg"]; pK0 = A["pK0"].mean(axis=0); quant = A["quant"]; eps = EPS[ie]
    nu0 = (A["pK0"] * A["absa"]).mean(axis=0)[:, 3]; flip = A["flip"].mean(axis=0)
    Kbar = A["s"].mean(axis=0)[:, 3]
    gk = max(g, 13)                                                  # sign kernel of generation 14 for n < 14
    kern = (nu0[gk] * A["deltas"], 1.0 - 2.0 * flip[gk])
    nodes = [(wg[m], 0.5, pK0[g, 7 * ie + m], quant[g, 7 * ie + m] * eps / (1.0 + eps * xg[m])) for m in range(7)]
    spk = hsg.CrossingSpectrum(nodes, kernel=kern); spp = hsg.CrossingSpectrum(nodes)
    out = np.zeros((5, len(MS), len(S_VALUES)))                      # crossing prediction, Poisson, closed, Psi, rho
    for iM, M in enumerate(MS):
        for i_s, s in enumerate(S_VALUES):
            out[0, iM, i_s] = spk.capacity_steps(M, s, centre=False)
            out[1, iM, i_s] = spp.capacity_steps(M, s, centre=False)
            out[2, iM, i_s] = hsg.capacity_closed(spp.Zeff, M, s)
            out[3, iM, i_s] = M * hsg.psi_cusp(spp.Zeff / (M * s * s))
            out[4, iM, i_s] = hsg.sharpness_ratio(spp.Zeff, M, s, Kbar[g])
    return out, spp.Z, spp.Zeff


def mean_se(a):
    a = np.asarray(a, dtype=float)
    return a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])


def judge(name, meas, se, pred, dom, flags=None, need=0):
    """Print the comparison on the settings of `dom`. Returns True if every setting lies inside the band
    of agreement, the r.m.s. relative deviation is at most 4 % and there are at least `need` settings."""
    n = int(dom.sum())
    if n == 0:
        print(f"{name}: no points in the domain" if flags is not None else f"{name}: no points")
        if flags is not None:
            flags[name.split()[0]] = False
        return False
    dev = meas - pred; tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5); rel = dev / meas
    nbad = int((np.abs(dev)[dom] > tol[dom]).sum()); rms = float(np.sqrt(np.mean(rel[dom] ** 2)))
    ok = nbad == 0 and rms <= 0.04 and n >= need
    print(f"{name}: {n} points; outside tolerance: {nbad}; r.m.s. relative deviation {rms:.4f}; mean signed"
          f" (measured - predicted) {np.mean(rel[dom]):+.4f}; largest |relative deviation| {np.max(np.abs(rel[dom])):.4f};"
          f" capacities {meas[dom].min():.1f} .. {meas[dom].max():.1f}" + ("" if flags is None else "; " + ("every setting inside the band, r.m.s. <= 4 %" if ok else "not every setting inside the band, or r.m.s. > 4 %, or too few settings")))
    if flags is not None:
        flags[name.split()[0]] = ok
    return ok


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    fine = [(FINE["ir"], FINE["ie"], s, n) for n in sorted(FINE["grids"], reverse=True) for s in FINE["seeds"]]
    tasks = fine + [(ir, ie, s, N0) for ir, r in enumerate(RUNS) for ie in range(len(EPS)) for s in r["seeds"]]
    ptasks = [(ir, ie, g) for ir in range(len(RUNS)) for ie in range(len(EPS)) for g in range(DEPTH)]
    with Pool(WORKERS) as mp:
        res = dict(zip(tasks, mp.imap(cap_task, tasks, chunksize=1)))
        print(f"features and covariances done, {len(tasks)} pool runs [{time.time() - t0:.0f} s]", flush=True)
        pres = dict(zip(ptasks, mp.imap(predict_task, ptasks, chunksize=4)))
    print(f"predictions done [{time.time() - t0:.0f} s]", flush=True)

    out, flags, allpts = {}, {}, []
    for ir, r in enumerate(RUNS):
        T0 = r["T0"]; tag = f"T{T0:g}"
        Kbar = np.load(r["kernel"])["s"].mean(axis=0)[:, 3]
        meas = np.zeros((len(EPS), DEPTH, len(MS), len(S_VALUES))); se = np.zeros_like(meas)
        counts = np.zeros((len(r["seeds"]), len(EPS), DEPTH, MMAX), dtype=np.int32)
        caps_seed = np.zeros((len(r["seeds"]),) + meas.shape)
        for ie in range(len(EPS)):
            for k, s in enumerate(r["seeds"]):
                caps_seed[k, ie] = res[ir, ie, s, N0][0]; counts[k, ie] = res[ir, ie, s, N0][1]
            meas[ie], se[ie] = mean_se(caps_seed[:, ie])
        pred = np.array([[pres[ir, ie, g][0] for g in range(DEPTH)] for ie in range(len(EPS))])    # (eps, n, 5, M, s)
        crossing, poisson, closed, psi, rho = (pred[:, :, k] for k in range(5))
        Z = np.array([[pres[ir, ie, g][1] for g in range(DEPTH)] for ie in range(len(EPS))])
        Zeff = np.array([[pres[ir, ie, g][2] for g in range(DEPTH)] for ie in range(len(EPS))])
        zgrid = counts.mean(axis=(0, 3))                                                           # (eps, n)
        gen_ok = (Kbar >= 10.0)[None, :] & (Z <= N0 / 20)                                          # (eps, n)
        for ie, eps in enumerate(EPS):
            print(f"\n=== T0 = {T0}, eps = {eps}, {len(r['seeds'])} measurement pools: generation, Kbar_n, Z (rate), Z (grid); then for"
                  f" M = 64, 256, 1024 at s = 0.05, 0.2 and 0.8: measured / crossing prediction / closed form (rho) ===")
            for g in range(DEPTH):
                row = f"{g + 1:3d} {Kbar[g]:7.1f} {Z[ie, g]:9.3f} {zgrid[ie, g]:9.3f} |"
                for iM in range(len(MS)):
                    for i_s in (0, 2, 4):
                        row += f" {meas[ie, g, iM, i_s]:6.1f}/{crossing[ie, g, iM, i_s]:6.1f}/{closed[ie, g, iM, i_s]:6.1f}({min(rho[ie, g, iM, i_s], 9.99):4.2f})"
                    row += " |"
                print(row)
        print(f"\n--- T0 = {T0}: comparisons ---")
        d1 = (gen_ok & (Z >= 1.0))[:, :, None, None] & (meas >= 10.0)
        judge(f"crossing_{tag} crossing prediction (measured sign kernel), Kbar >= 10, 1 <= Z <= N/20, C >= 10", meas, se, crossing, d1, flags)
        d2 = (gen_ok & (Z >= Z_MIN_CLOSED))[:, :, None, None] & (rho <= RHO_MAX) & (meas >= 5.0)
        judge(f"closed_{tag} closed form, Kbar >= 10, 10 <= Z <= N/20, rho <= {RHO_MAX}, C >= 5", meas, se, closed, d2, flags)
        print("further comparisons:")
        judge("   Poisson sign kernel on the domain of the crossing prediction", meas, se, poisson, d1)
        d0 = gen_ok[:, :, None, None] & (meas >= 5.0)
        judge("   crossing prediction on the domain C >= 5, all Z", meas, se, crossing, d0)
        judge("   Poisson variant on the domain C >= 5, all Z", meas, se, poisson, d0)
        judge("   M Psi(u) on the sharp-step domain", meas, se, psi, d2)
        judge("   crossing prediction on the sharp-step domain", meas, se, crossing, d2)
        gz = (gen_ok & (Z >= Z_MIN_CLOSED))[:, :, None, None] & (meas >= 5.0)
        for a, b in ((0.05, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 1e9)):
            judge(f"   closed form, Z >= 10, {a} < rho <= {b:g}", meas, se, closed, gz & (rho > a) & (rho <= b))
        for a, b in ((1.0, 3.0), (3.0, 10.0)):
            judge(f"   closed form, {a:g} <= Z < {b:g}, rho <= {RHO_MAX}", meas, se, closed,
                  (gen_ok & (Z >= a) & (Z < b))[:, :, None, None] & (rho <= RHO_MAX) & (meas >= 5.0))
        if int(d1.sum()):
            rel = (meas - crossing) / meas
            print("   crossing prediction, r.m.s. relative deviation by s:",
                  [round(float(np.sqrt(np.mean(rel[:, :, :, i][d1[:, :, :, i]] ** 2))), 4) if d1[:, :, :, i].any() else None for i in range(len(S_VALUES))],
                  " by M:", [round(float(np.sqrt(np.mean(rel[:, :, i][d1[:, :, i]] ** 2))), 4) if d1[:, :, i].any() else None for i in range(len(MS))],
                  " by eps:", [round(float(np.sqrt(np.mean(rel[i][d1[i]] ** 2))), 4) if d1[i].any() else None for i in range(len(EPS))])
        for nm, pr, dm in (("crossing prediction", crossing, d1), ("closed form", closed, d2)):
            dev = meas - pr; tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5)
            for ie, g, iM, i_s in np.argwhere(dm & (np.abs(dev) > tol))[:40]:
                print(f"   outside ({nm}): eps {EPS[ie]}, n {g + 1}, M {MS[iM]}, s {S_VALUES[i_s]}: measured {meas[ie, g, iM, i_s]:.2f} ± {se[ie, g, iM, i_s]:.2f},"
                      f" predicted {pr[ie, g, iM, i_s]:.2f}")
        sat = closed <= 0.8 * (np.array(MS)[:, None] / (1.0 + S_VALUES[None, :] ** 2))[None, None]
        allpts.append((meas[d2 & sat], se[d2 & sat], closed[d2 & sat], psi[d2 & sat], crossing[d2 & sat]))
        # ---- Fano factor
        mean_p = counts.mean(axis=3); var_p = counts.var(axis=3, ddof=1)                           # (pool, eps, n)
        F_p = var_p / np.maximum(mean_p, 1e-12)
        F, F_se = mean_se(F_p)
        print(f"\n--- T0 = {T0}: variance / mean of the number of sign changes per feature (1024 features per pool,"
              f" {len(r['seeds'])} pools; ± standard error over the pools) ---")
        print("  n   Kbar |" + "".join(f"  eps = {e:<5}: Z (rate), counted, F ± s.e.        |" for e in EPS))
        for g in range(DEPTH):
            if Kbar[g] < 10.0:
                continue
            row = f"{g + 1:3d} {Kbar[g]:6.1f} |"
            for ie in range(len(EPS)):
                flag = " " if gen_ok[ie, g] else "*"
                row += f" {Z[ie, g]:9.3f} {zgrid[ie, g]:9.3f}  {F[ie, g]:.3f} ± {F_se[ie, g]:.3f}{flag}       |"
            print(row)
        print("  (* more than N/20 sign changes per feature: not resolved by the grid, excluded)")
        ent = gen_ok & (Z >= 0.3) & (Z <= 100.0)
        per_pool = np.array([F_p[k][ent].mean() for k in range(len(r["seeds"]))])
        mF, sF = per_pool.mean(), per_pool.std(ddof=1) / np.sqrt(len(per_pool))
        below = int((F[ent] < 1.0).sum()); sig = int(((1.0 - F[ent]) > 2 * F_se[ent]).sum())
        line = (f"entries with 0.3 <= Z <= 100: {int(ent.sum())}; mean of F {F[ent].mean():.4f} (mean over entries per pool:"
                f" {mF:.4f} ± {sF:.4f}, pools {np.round(per_pool, 3)}); range {F[ent].min():.3f} .. {F[ent].max():.3f}; F < 1 in {below};"
                f" below 1 by more than 2 s.e. in {sig}; median s.e. of an entry {np.median(F_se[ent]):.4f}")
        if ir == 0:
            ok_a = 0.88 <= F[ent].mean() <= 0.94; ok_b = below >= 0.9 * ent.sum()
            flags["fano_mean"], flags["fano_below_one"] = bool(ok_a), bool(ok_b)
            print("count statistics: " + line + f"; mean in [0.88, 0.94]: {'yes' if ok_a else 'no'}")
            print(f"entries with F < 1: {below} of {int(ent.sum())}; at least 90 %: {'yes' if ok_b else 'no'}")
        else:
            print("count statistics: " + line)
        allg = gen_ok
        print(f"   all resolved entries with Kbar >= 10: {int(allg.sum())}; range {F[allg].min():.3f} .. {F[allg].max():.3f}; F < 1 in {int((F[allg] < 1).sum())}")
        out.update({f"meas_{tag}": meas, f"se_{tag}": se, f"caps_seed_{tag}": caps_seed, f"counts_{tag}": counts,
                    f"printed_{tag}": crossing, f"poisson_{tag}": poisson, f"closed_{tag}": closed, f"psi_{tag}": psi, f"rho_{tag}": rho,
                    f"Z_{tag}": Z, f"Zeff_{tag}": Zeff, f"zgrid_{tag}": zgrid, f"Kbar_{tag}": Kbar, f"dom_printed_{tag}": d1,
                    f"dom_closed_{tag}": d2, f"fano_{tag}": F, f"fano_se_{tag}": F_se, f"fano_pool_{tag}": F_p})

    print("\n--- both temperatures: closed form away from saturation ---")
    m_, se_, c_, p_, k_ = (np.concatenate([a[i] for a in allpts]) for i in range(5))
    judge("closed_unsaturated closed form, sharp-step domain and C_closed <= 0.8 M/(1+s^2)", m_, se_, c_, np.ones(len(m_), bool), flags, need=40)
    print("further comparisons:")
    judge("   M Psi(u) on the same points", m_, se_, p_, np.ones(len(m_), bool))
    judge("   crossing prediction on the same points", m_, se_, k_, np.ones(len(m_), bool))

    # ---- grid refinement: three grids on the same three pools, T0 = 0.3, eps = 0.3
    ir, ie = FINE["ir"], FINE["ie"]
    Zr = out["Z_T0.3"][ie]
    print(f"\n--- grid refinement: T0 = 0.3, eps = 0.3, pools [91, 0, 2, P, 0..2] on three grids; M = 1024; mean ± s.e. over the three pools ---")
    print("  n   Z (rate) | grid N: counted / rate; capacity at s = 0.05, 0.2, 0.8; bound mean over blocks of M v/(v+s^2) at the same s")
    grids = (N0,) + tuple(sorted(FINE["grids"]))
    fine_caps = np.zeros((len(grids), len(FINE["seeds"]), DEPTH, len(MS), len(S_VALUES))); fine_bound = np.zeros_like(fine_caps)
    fine_z = np.zeros((len(grids), len(FINE["seeds"]), DEPTH))
    for ig, n in enumerate(grids):
        for k, s in enumerate(FINE["seeds"]):
            fine_caps[ig, k], cnt, fine_bound[ig, k] = res[ir, ie, s, n]
            fine_z[ig, k] = cnt.mean(axis=1)
    for g in range(17, DEPTH):
        for ig, n in enumerate(grids):
            c, cse = mean_se(fine_caps[ig, :, g, 2]); b = fine_bound[ig, :, g, 2].mean(axis=0)
            print(f"{g + 1:3d} {Zr[g]:9.1f} | N = {n:5d}: {fine_z[ig, :, g].mean() / Zr[g]:.3f};"
                  + "".join(f"  {c[i]:7.1f} ± {cse[i]:.1f}" for i in (0, 2, 4)) + ";  bound" + "".join(f" {b[i]:7.1f}" for i in (0, 2, 4)))
    out.update(fine_grids=np.array(grids), fine_caps=fine_caps, fine_bound=fine_bound, fine_z=fine_z)

    print("\nsummary (every setting inside the band with r.m.s. <= 4 %; count statistics as stated above):",
          " | ".join(f"{k}: {'yes' if v else 'no'}" for k, v in flags.items()))
    print("crossing prediction inside the band at both temperatures:", "yes" if flags.get("crossing_T0.3") and flags.get("crossing_T0.5") else "no",
          "| closed form inside the band on its sharp-step domain:", "yes" if all(flags.get(k) for k in ("closed_T0.3", "closed_T0.5", "closed_unsaturated")) else "no",
          "| variance of the counts below their mean:", "yes" if flags.get("fano_mean") and flags.get("fano_below_one") else "no")
    np.savez_compressed(OUT + "/capacity_comparison.npz", eps=np.array(EPS), Ms=np.array(MS), s_values=S_VALUES, N=N0, **out)
    print(f"total time {time.time() - t0:.0f} s")
