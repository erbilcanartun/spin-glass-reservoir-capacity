"""Deviation of the extrapolated capacity as a function of the distance n - n0, and the drift of the exponents.

Crossing statistics of generation n0 = 14, carried to n = 15..24 with the published exponents
theta = 0.25519 and d_s/2 = 1 (extrapolation.py), predict slightly too much capacity, and the excess
grows with n - n0; the local exponents of the calibration pools lie below the asymptotic values at
these generations. This script evaluates the scaling rule of extrapolation.py once more with the
exponents of the calibration pools over the extrapolated range itself: least-squares slopes of
log2 rho_0 and of log2 <|a|> against n at generations 14..24, at every node, averaged over the seven
nodes of a window. The statistics of generation 14 and the sign kernel are those of the extrapolation
with published exponents; only the two exponents differ. Because they use information from n > 14,
the exponents of n = 14-24 do not give a prediction of larger blocks; they isolate the contribution
of the exponents to the deviation.

Printed, for T0 = 0.3 and 0.5: the exponents of n = 14-24 by window; for all settings of the
extrapolation comparison and for those whose same-generation prediction is below 80 % of the ceiling
M / (1 + s^2), the mean signed, r.m.s. and largest relative deviation of four predictions (published
exponents, effective exponents of n = 10-14, exponents of n = 14-24, same-generation statistics); the
same by n - n0 below 80 % of the ceiling; and, for the main comparison at the same generation, the
largest relative deviation and the number of distinct window-depth pairs.

Inputs (no new simulation): calibration arrays of crossing_statistics.py, measured capacities of
capacity_comparison.py and calibration_replicas.py (six pools per window), stored predictions in
../results/extrapolation.npz.

Run from code/ (nine worker processes):
    python extrapolation_drift.py    summary to standard output, saved as ../results/extrapolation_drift_log.txt
Output: ../results/extrapolation_drift.npz (by_distance_<T0>: rows of n - n0, settings, then mean
signed and r.m.s. % for the four predictions; pred_R_<T0>: prediction with the exponents of n = 14-24).
"""
from multiprocessing import Pool
import numpy as np
import extrapolation as ex
import capacity_comparison as cc

RESULTS = "../results"
RANGE_GENS = tuple(range(14, 25))
EPS, DEPTH = ex.EPS, ex.DEPTH
MS, S_VALUES = np.array(ex.MS), np.array(ex.S_VALUES)


def range_exponents(ir, ie):
    """theta and d_s/2 of the calibration over generations RANGE_GENS, as in extrapolation.effective_exponents."""
    c = ex.calibration(ir); g = np.array(RANGE_GENS) - 1; n = np.array(RANGE_GENS, dtype=float)
    th = -np.mean([np.polyfit(n, np.log2(c["pK0"][g, m]), 1)[0] for m in range(7 * ie, 7 * ie + 7)])
    ds = np.mean([np.polyfit(n, np.log2(c["absa"][g, m]), 1)[0] for m in range(7 * ie, 7 * ie + 7)])
    return float(th), float(ds)


def rel_stats(meas, pred, sel):
    rel = ((meas - pred) / meas)[sel]
    return 100 * rel.mean(), 100 * np.sqrt(np.mean(rel ** 2)), 100 * np.abs(rel).max()


def main():
    stored = np.load(f"{RESULTS}/extrapolation.npz")
    ref = np.load(f"{RESULTS}/capacity_comparison.npz")
    extra = np.load(f"{RESULTS}/calibration_replicas.npz")["extra_caps"]
    ceil = (MS[:, None] / (1.0 + S_VALUES[None, :] ** 2))[None, None]
    gens = np.arange(DEPTH)[None, :, None, None]
    g0 = ex.N0_PRIMARY - 1
    tasks, expo = [], {}
    for ir in range(2):
        dom = stored[f"dom_T{cc.RUNS[ir]['T0']:g}"]
        for ie in range(len(EPS)):
            expo[ir, ie] = range_exponents(ir, ie)
            for g in range(g0 + 1, DEPTH):
                if dom[ie, g].any():
                    tasks.append((ir, ie, g, g0, *expo[ir, ie], dom[ie, g]))
    with Pool(ex.WORKERS) as mp:
        res = mp.map(ex.predict_task, tasks, chunksize=1)

    out = {}
    for ir in range(2):
        T0 = cc.RUNS[ir]["T0"]; tag = f"T{T0:g}"
        meas, dom, printed = stored[f"meas_{tag}"], stored[f"dom_{tag}"], stored[f"printed_{tag}"]
        pred_r = np.full(meas.shape, np.nan)
        for t, r in zip(tasks, res):
            if t[0] == ir:
                pred_r[t[1], t[2]] = r
        low = dom & (printed <= 0.8 * ceil)
        preds = (("published exponents", stored[f"pred_X1_{tag}"]), ("effective exponents of n = 10-14", stored[f"pred_X2_{tag}"]),
                 ("exponents of n = 14-24", pred_r), ("same-generation statistics", printed))
        print(f"\n=== T0 = {T0} ===")
        print("exponents over generations 14..24 (theta, d_s/2) by window:",
              [tuple(round(v, 4) for v in expo[ir, ie]) for ie in range(len(EPS))])
        for name, p in preds:
            a, b = rel_stats(meas, p, dom), rel_stats(meas, p, low)
            print(f"  {name:32s}: all {int(dom.sum())} settings: mean {a[0]:+.2f} %, r.m.s. {a[1]:.2f} %, largest {a[2]:.1f} %;"
                  f" below 80 % of the ceiling ({int(low.sum())}): mean {b[0]:+.2f} %, r.m.s. {b[1]:.2f} %, largest {b[2]:.1f} %")
        print("  below 80 % of the ceiling, by n - n0: settings | mean signed % (r.m.s. %) for published exponents | effective exponents of n = 10-14"
              " | exponents of n = 14-24 | same-generation statistics")
        rows = []
        for D in range(1, DEPTH - g0):
            d = low & (gens == g0 + D)
            if d.any():
                st = [rel_stats(meas, p, d) for _, p in preds]
                rows.append([D, int(d.sum())] + [v for s in st for v in s[:2]])
                print(f"    {D:2d}: {int(d.sum()):3d} | " + " | ".join(f"{s[0]:+5.2f} ({s[1]:4.2f})" for s in st))
        out[f"by_distance_{tag}"] = np.array(rows)
        out[f"pred_R_{tag}"] = pred_r

        # main comparison at the same generation: largest deviation, independent units
        caps = ex.measured(ref, extra, ir); mean6 = caps.mean(axis=0)
        dm = ref[f"dom_printed_{tag}"]
        a = rel_stats(mean6, ref[f"printed_{tag}"], dm)
        pairs = int(dm.any(axis=(2, 3)).sum())
        print(f"  main comparison, same generation: {int(dm.sum())} settings in {pairs} window-depth pairs;"
              f" r.m.s. {a[1]:.2f} %, mean {a[0]:+.2f} %, largest {a[2]:.2f} %")
    np.savez(f"{RESULTS}/extrapolation_drift.npz", **out)


if __name__ == "__main__":
    main()
