"""Capacity on a second set of measurement pools, at T0 = 0.3 and T0 = 0.5, against the
step-resolved crossing prediction with the Poisson sign kernel and against an equal-weight rule.

The step-resolved prediction (hsg.CrossingSpectrum.capacity_steps) keeps steep and shallow steps
apart: they are carried by different features, so they do not share a read-out weight equally. The
equal-weight rule (capacity(profile=True)) gives the same weight to all steps of a feature set.

Measurement: pools of P = 32768 couplings, grid of N = 8192 input midpoints, generations 1..24,
eps = 0.03, 0.1, 0.3, blocks of M = 64, 256, 1024 from the first 1024 pool members, read-out noise
s = 0.05 .. 0.8, three pools per window. Seeds [32, temperature index, window index, P, seed] with
seeds 6, 7, 8 at T0 = 0.3 and 0, 1, 2 at T0 = 0.5 (disjoint from those of capacity_comparison.py).
Prediction from crossing_statistics.npz and crossing_statistics_T0.5.npz only (nothing fitted):
 steps_*           capacity_steps(centre=False) with the Poisson sign kernel, the leading-order form
                   (sums over modes replaced by integrals; terms of order one not included);
 steps_centred_*   the same with the term of the lowest mode (centre=True); the measured capacities
                   lie between the two variants, because features that do not change sign add a
                   positive term of the same order that the step model lacks;
 prof_*            the equal-weight rule;
 cusp_*            the sharp-step estimate M Psi(Z_eff / (M s^2)).
Comparison domain: generations with Kbar_n(T0) >= 10 (printed as s_n) and Z <= N/20, measured C >= 5, all eps, M, s
(domain_*). Band of agreement max(6 % of C_meas, 2 s.e., 0.5); the summary states whether every
setting lies inside it with an r.m.s. relative deviation of at most 4 %.
The stored capacities are also read by models_capacity.py, phase_capacity.py, stored_checks.py and
scale_conditions.py.

Run from this folder (after crossing_statistics.py for T0 = 0.3 and 0.5):
    python capacity_second_pools.py | tee ../results/capacity_second_pools_log.txt
About 30 minutes with 9 worker processes. Output: ../results/capacity_second_pools.npz.
"""
import time
from multiprocessing import Pool
import numpy as np
import hsg

DEPTH, N, P = 24, 8192, 32768
EPS = (0.03, 0.1, 0.3)
MS = (64, 256, 1024)
MMAX = 1024
S_VALUES = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
RUNS = [dict(T0=0.3, kernel="../results/crossing_statistics.npz", seeds=(6, 7, 8)),
        dict(T0=0.5, kernel="../results/crossing_statistics_T0.5.npz", seeds=(0, 1, 2))]
WORKERS = 9
X = -1.0 + (2.0 * np.arange(N) + 1.0) / N


def cap_task(args):
    ir, ie, seed = args
    T0, eps = RUNS[ir]["T0"], EPS[ie]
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

    hsg.pool_columns([32, ir, ie, P, seed], P, DEPTH, T0 * (1.0 + eps * X), visit, max(1, 2_000_000 // P))
    caps = np.zeros((DEPTH, len(MS), len(S_VALUES)))
    for g in range(DEPTH):
        cov = S[g] / N - np.outer(m1[g] / N, m1[g] / N)
        for iM, M in enumerate(MS):
            c = np.zeros(len(S_VALUES))
            for j in range(MMAX // M):
                ev = np.maximum(np.linalg.eigvalsh(cov[j * M:(j + 1) * M, j * M:(j + 1) * M]), 0.0)
                c += [np.sum(ev / (ev + s * s)) for s in S_VALUES]
            caps[g, iM] = c / (MMAX // M)
    return caps, cross.mean(axis=1)


def predict_task(args):
    ir, ie, g = args
    A = np.load(RUNS[ir]["kernel"])
    xg, wg = A["xg"], A["wg"]; pK0 = A["pK0"].mean(axis=0); quant = A["quant"]; eps = EPS[ie]
    nodes = [(wg[m], 0.5, pK0[g, 7 * ie + m], quant[g, 7 * ie + m] * eps / (1.0 + eps * xg[m])) for m in range(7)]
    sp = hsg.CrossingSpectrum(nodes, poisson=True)
    out = np.zeros((4, len(MS), len(S_VALUES)))
    for iM, M in enumerate(MS):
        for i_s, s in enumerate(S_VALUES):
            out[0, iM, i_s] = sp.capacity_steps(M, s, centre=False)
            out[1, iM, i_s] = sp.capacity(M, s, profile=True)
            out[2, iM, i_s] = M * hsg.psi_cusp(sp.Zeff / (M * s * s))
            out[3, iM, i_s] = sp.capacity_steps(M, s, centre=True)
    return out, sp.Z, sp.Zeff


def mean_se(a):
    a = np.asarray(a, dtype=float)
    return a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    tasks = [(ir, ie, s) for ir, r in enumerate(RUNS) for ie in range(len(EPS)) for s in r["seeds"]]
    ptasks = [(ir, ie, g) for ir in range(len(RUNS)) for ie in range(len(EPS)) for g in range(DEPTH)]
    with Pool(WORKERS) as mp:
        res = dict(zip(tasks, mp.imap(cap_task, tasks, chunksize=1)))
        print(f"features and covariances done [{time.time() - t0:.0f} s]", flush=True)
        pres = dict(zip(ptasks, mp.imap(predict_task, ptasks, chunksize=4)))
    print(f"predictions done [{time.time() - t0:.0f} s]", flush=True)
    out, flags = {}, {}
    for ir, r in enumerate(RUNS):
        T0 = r["T0"]
        s_n = np.load(r["kernel"])["s"].mean(axis=0)[:, 3]
        meas = np.zeros((len(EPS), DEPTH, len(MS), len(S_VALUES))); se = np.zeros_like(meas)
        zgrid = np.zeros((len(EPS), DEPTH))
        for ie in range(len(EPS)):
            meas[ie], se[ie] = mean_se([res[ir, ie, s][0] for s in r["seeds"]])
            zgrid[ie] = np.mean([res[ir, ie, s][1] for s in r["seeds"]], axis=0)
        pred = np.array([[pres[ir, ie, g][0] for g in range(DEPTH)] for ie in range(len(EPS))])   # (eps, n, 4, M, s)
        steps, prof, cusp, steps_c = pred[:, :, 0], pred[:, :, 1], pred[:, :, 2], pred[:, :, 3]
        Z = np.array([[pres[ir, ie, g][1] for g in range(DEPTH)] for ie in range(len(EPS))])
        Zeff = np.array([[pres[ir, ie, g][2] for g in range(DEPTH)] for ie in range(len(EPS))])
        for ie, eps in enumerate(EPS):
            print(f"\n=== T0 = {T0}, eps = {eps}: generation, s_n, Z (Kac-Rice), Z (grid); then for M = 64, 256, 1024"
                  f" at s = 0.05 and s = 0.2: measured / step-resolved prediction / equal-weight rule ===")
            for g in range(DEPTH):
                row = f"{g + 1:3d} {s_n[g]:7.1f} {Z[ie, g]:9.3f} {zgrid[ie, g]:9.3f} |"
                for iM in range(len(MS)):
                    for i_s in (0, 2):
                        row += f" {meas[ie, g, iM, i_s]:7.1f}/{steps[ie, g, iM, i_s]:7.1f}/{prof[ie, g, iM, i_s]:7.1f}"
                    row += " |"
                print(row)
        dom = ((s_n >= 10.0)[None, :] & (Z <= N / 20))[:, :, None, None] & (meas >= 5.0)
        dev = meas - steps; tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5); rel = dev / meas
        nbad = int((np.abs(dev)[dom] > tol[dom]).sum()); rms = float(np.sqrt(np.mean(rel[dom] ** 2)))
        ok = nbad == 0 and rms <= 0.04
        flags[T0] = ok
        print(f"\nT0 = {T0}, step-resolved prediction: {int(dom.sum())} points in the domain (generations"
              f" {np.arange(1, DEPTH + 1)[s_n >= 10.0].min()}..24 by s_n); outside tolerance: {nbad}; r.m.s. relative deviation {rms:.4f};"
              f" mean signed {np.mean(rel[dom]):+.4f}; largest |relative deviation| {np.max(np.abs(rel[dom])):.4f};", "every setting inside the band, r.m.s. <= 4 %" if ok else "not every setting inside the band, or r.m.s. > 4 %")
        for name, p in (("step-resolved with lowest-mode term", steps_c), ("equal-weight rule", prof), ("M Psi(u)", cusp)):
            rr = (meas - p) / meas
            print(f"   for comparison, {name}: r.m.s. relative deviation {np.sqrt(np.mean(rr[dom] ** 2)):.4f},"
                  f" largest {np.max(np.abs(rr[dom])):.4f}, outside the same tolerance {int((np.abs(meas - p)[dom] > tol[dom]).sum())}")
        print("   r.m.s. relative deviation by s:", [round(float(np.sqrt(np.mean(rel[:, :, :, i][dom[:, :, :, i]] ** 2))), 4) for i in range(len(S_VALUES))],
              " by M:", [round(float(np.sqrt(np.mean(rel[:, :, i][dom[:, :, i]] ** 2))), 4) for i in range(len(MS))],
              " by eps:", [round(float(np.sqrt(np.mean(rel[i][dom[i]] ** 2))), 4) for i in range(len(EPS))])
        if nbad:
            for ie, g, iM, i_s in np.argwhere(dom & (np.abs(dev) > tol))[:40]:
                print(f"   outside: eps {EPS[ie]}, n {g + 1}, M {MS[iM]}, s {S_VALUES[i_s]}: measured {meas[ie, g, iM, i_s]:.2f} ± {se[ie, g, iM, i_s]:.2f},"
                      f" predicted {steps[ie, g, iM, i_s]:.2f}")
        tag = f"T{T0:g}"
        out.update({f"meas_{tag}": meas, f"se_{tag}": se, f"steps_{tag}": steps, f"steps_centred_{tag}": steps_c, f"prof_{tag}": prof, f"cusp_{tag}": cusp,
                    f"Z_{tag}": Z, f"Zeff_{tag}": Zeff, f"zgrid_{tag}": zgrid, f"s_n_{tag}": s_n, f"domain_{tag}": dom})
    print("\nsummary (every setting inside the band with r.m.s. <= 4 %):", " | ".join(f"T0 = {T0}: {'yes' if v else 'no'}" for i, (T0, v) in enumerate(flags.items())),
          "| at both temperatures:", "yes" if all(flags.values()) else "no")
    np.savez_compressed("../results/capacity_second_pools.npz", eps=np.array(EPS), Ms=np.array(MS), s_values=S_VALUES, N=N, **out)
    print(f"total time {time.time() - t0:.0f} s")
