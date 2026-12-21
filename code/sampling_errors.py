"""Sampling errors of the comparison between the crossing prediction and the measured capacities,
from the arrays of calibration_replicas.py, on the stored domain of the main comparison
(dom_printed_* of capacity_comparison.npz), which the script checks to coincide with the settings
with Kbar_n >= 10, 1 <= Z <= N/20 and predicted C >= 10.

For T0 = 0.3 (six measurement pools) and T0 = 0.5 (six pools: seeds 0..2 of capacity_comparison.py
and 3..5 of calibration_replicas.py) it prints
 - the r.m.s. relative deviation of the stored crossing prediction (pooled calibration), of the
   average of the four per-pool predictions and of each per-pool prediction, on the full domain and
   on the settings below 80 % of the ceiling M / (1 + s^2);
 - median relative standard errors of the measurement and of the calibration;
 - bootstrap standard errors of the r.m.s. deviation (5000 whole-pool draws, seed 302; measurement
   pools resampled within each window, the four calibrations resampled with the same draw at both
   temperatures; measurement, calibration and joint) with their 2.5 and 97.5 percentiles;
 - signed residuals and single-pool r.m.s. deviations by window.

Reads ../results/capacity_comparison.npz and calibration_replicas.npz. Run from this folder:
    python sampling_errors.py | tee ../results/sampling_errors_log.txt
"""
import numpy as np
from calibration_replicas import RESULTS, TEMPS


def rms(arr):
    return np.sqrt(np.mean(arr**2, axis=-1))


def score(measured, predicted):
    return 100 * rms((measured - predicted) / measured)


def report(ir, ref, run, calib_weights, rng):
    temp = TEMPS[ir]
    tag = f"T{temp}"
    pools = ref[f"caps_seed_{tag}"]
    if ir == 1:
        pools = np.concatenate([pools, run["extra_caps"]], axis=0)
    pooled = ref[f"printed_{tag}"]
    z = ref[f"Z_{tag}"]
    depth_ok = (ref[f"Kbar_{tag}"] >= 10) & (z >= 1) & (z <= ref["N"] / 20)
    domain = depth_ok[:, :, None, None] & (pooled >= 10)
    np.testing.assert_array_equal(domain, ref[f"dom_printed_{tag}"])
    print(f"T0={temp}: {domain.sum()} settings in {domain.any(axis=(2,3)).sum()} window-depth pairs")
    preds = run["predictions"][ir]
    assert np.isfinite(preds[:, domain]).all() and np.isfinite(pools).all()
    mean = pools.mean(axis=0)
    n = len(pools)
    feature_weights = [rng.multinomial(n, np.full(n, 1/n), len(calib_weights))/n for _ in z]
    ceiling = ref["Ms"][:, None] / (1 + ref["s_values"]**2)
    for label, mask in [("full", domain), ("below ceiling fraction 0.8", domain & (pooled < 0.8 * ceiling))]:
        pred = preds[:, mask]
        point = mean[mask]
        fbar = pred.mean(axis=0)
        boot_meas = np.hstack([w @ pools[:, ie][:, mask[ie]] for ie, w in enumerate(feature_weights)])
        boot_pred = calib_weights @ pred
        cv = 100 * pools[:, mask].std(axis=0, ddof=1) / (np.sqrt(n) * point)
        print(f"{label} ({mask.sum()}): RMS stored F {score(point, pooled[mask]):.4f}%, "
              f"average replica F {score(point, fbar):.4f}%; "
              f"max relative shift F {100*np.max(abs(fbar/pooled[mask]-1)):.4f}%; "
              f"RMS by calibration {score(point, pred).round(4)}%")
        print(f"median cellwise relative SE: measured {np.median(cv):.4f}%, "
              f"calibration {np.median(100*pred.std(axis=0,ddof=1)/(2*fbar)):.4f}%")
        for name, measured, predicted in [("measurement", boot_meas, fbar),
                                          ("calibration", point, boot_pred),
                                          ("joint", boot_meas, boot_pred)]:
            scores = score(measured, predicted)
            print(f"  {name}: bootstrap SE of RMS {scores.std(ddof=1):.4f} pp; "
                  f"descriptive percentile range {np.percentile(scores,[2.5,97.5]).round(4)}%")
    for ie, eps in enumerate(ref["eps"]):
        mask = domain[ie]
        f = pooled[ie][mask]
        residual = 100*(pools[:, ie][:,mask]/f-1)
        means = residual.mean(axis=1)
        print(f" eps={eps}: signed residual {means.mean():+.4f} +/- {means.std(ddof=1)/np.sqrt(n):.4f} pp, "
              f"single-pool RMS {np.sqrt(np.mean(residual**2)):.4f}%")
        subset = mask & (pooled[ie] < 0.8 * ceiling)
        observed = pools[:, ie][:, subset]
        forecast = preds[:, ie][:, subset]
        boot_scores = score(feature_weights[ie] @ observed, calib_weights @ forecast)
        print(f"   below 0.8: {subset.sum()} cells, RMS {score(observed.mean(axis=0), forecast.mean(axis=0)):.4f}"
              f" +/- {boot_scores.std(ddof=1):.4f} pp")


if __name__ == "__main__":
    rng = np.random.default_rng(302)
    calib_weights = rng.multinomial(4, np.full(4, 0.25), 5000)/4
    print("5000 whole-pool bootstrap draws, seed 302; calibrations paired across temperatures")
    with np.load(RESULTS/"capacity_comparison.npz") as ref, np.load(RESULTS/"calibration_replicas.npz") as run:
        for ir in range(2):
            report(ir, ref, run, calib_weights, rng)
