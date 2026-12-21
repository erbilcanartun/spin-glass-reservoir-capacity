"""Extrapolated capacity on the settings away from the ceiling, and its sensitivity to the crossing rate.

At large blocks many settings of the extrapolation comparison lie near the ceiling M / (1 + s^2),
where any prediction that respects the bound agrees with the measurement. This script reads
../results/extrapolation.npz (no new computation) and prints, for T0 = 0.3 and 0.5, on the settings
whose same-generation prediction is below 80 % of the ceiling:
 - number of settings, settings outside the band of agreement max(6 % of C_meas, 2 s.e., 0.5),
   r.m.s. and mean signed relative deviation for the predictions of extrapolation.py (published
   exponents, effective exponents of n = 10-14, published exponents with theta = 0.205 and 0.305,
   statistics of n = 14 without scaling, same-generation statistics) and for its baselines L (line
   through log2 C) and Q (parabola through log2 C);
 - the same by dn = n - 14, with the share of all settings at that dn;
 - the sensitivity d ln C / d ln Z of the capacity to the crossing rate, from the finite difference
   between the predictions with theta = 0.205 and 0.305 (rate ratio 2^(0.1 dn)).

Run from code/:
    python extrapolation_sensitivity.py    summary to standard output, saved as ../results/extrapolation_sensitivity_log.txt
"""
import numpy as np

A = np.load("../results/extrapolation.npz")
MS, S = A["Ms"], A["s_values"]
ceil = (MS[:, None] / (1.0 + S[None, :] ** 2))[None, None]
gens = np.arange(24)[None, :, None, None]


def st(meas, se, pred, dom):
    dev = meas - pred; tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5); rel = dev / meas
    return int(dom.sum()), int((np.abs(dev)[dom] > tol[dom]).sum()), 100 * np.sqrt(np.mean(rel[dom] ** 2)), 100 * np.mean(rel[dom])


for tag in ("T0.3", "T0.5"):
    meas, se, dom, printed = (A[f"{k}_{tag}"] for k in ("meas", "se", "dom", "printed"))
    low = dom & (printed <= 0.8 * ceil)
    print(f"\n=== {tag}: settings below 80 % of the ceiling: {int(low.sum())} of {int(dom.sum())} ===")
    for name in ("X1", "X2", "theta=0.205", "theta=0.305", "frozen"):
        n, bad, rms, mean = st(meas, se, A[f"pred_{name}_{tag}"], low)
        print(f"  {('published exponents' if name == 'X1' else 'effective exponents of n = 10-14' if name == 'X2' else 'n = 14 without scaling' if name == 'frozen' else 'published exponents, ' + name):36s}: {n} settings; outside the band {bad}; r.m.s. {rms:.2f} %; mean signed {mean:+.2f} %")
    n, bad, rms, mean = st(meas, se, printed, low)
    print(f"  {'same-generation statistics':36s}: {n} settings; outside the band {bad}; r.m.s. {rms:.2f} %; mean signed {mean:+.2f} %")
    for nm in ("L", "Q"):
        n, bad, rms, mean = st(meas, se, A[f"{nm}_{tag}"], low)
        print(f"  {'baseline ' + nm:36s}: {n} settings; outside the band {bad}; r.m.s. {rms:.2f} %; mean signed {mean:+.2f} %")
    print("  by dn (below 80 % of the ceiling): settings | published exponents r.m.s., mean | effective exponents of n = 10-14 r.m.s., mean"
          " | same-generation r.m.s. | share of all settings at this dn")
    for D in range(1, 11):
        d = low & (gens == 13 + D); alln = int((dom & (gens == 13 + D)).sum())
        if d.any():
            a, b, c = st(meas, se, A[f"pred_X1_{tag}"], d), st(meas, se, A[f"pred_X2_{tag}"], d), st(meas, se, printed, d)
            print(f"    dn = {D:2d}: {a[0]:3d} | {a[2]:5.2f} {a[3]:+6.2f} | {b[2]:5.2f} {b[3]:+6.2f} | {c[2]:5.2f} | {a[0]}/{alln}")
    # sensitivity: d ln C / d ln Z from the two shifted-theta runs (rate ratio 2^(0.1 dn))
    lo, hi = A[f"pred_theta=0.305_{tag}"], A[f"pred_theta=0.205_{tag}"]
    dn = np.broadcast_to(gens - 13, meas.shape).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        sens = np.log(hi / lo) / (0.1 * dn * np.log(2.0))
    print(f"  d ln C / d ln Z (from theta = 0.205 against 0.305): median {np.median(sens[dom]):.3f} on all settings,"
          f" {np.median(sens[low]):.3f} below 80 % of the ceiling, {np.median(sens[dom & ~low]):.3f} above")
