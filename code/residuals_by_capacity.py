"""Residuals of the crossing prediction by predicted capacity, with noise floors, on the domain and
pools of sampling_errors.py (dom_printed_* of capacity_comparison.npz).

Uses stored arrays only. Measurement pools with seeds [91, temperature index, window index, 32768,
seed 0..5] (capacity_comparison.py and calibration_replicas.py); four calibration pools with seeds
[21, 0..3]. Bins of predicted C (10-30, 30-100, 100-300, >= 300) use the pooled-calibration
prediction, which is independent of the measurement noise. Residuals and noise floors refer to the
six-pool mean minus the mean of the four per-calibration predictions; relative quantities are
divided by the measured means. Also printed: the signed and absolute mean residual of the stored
measured mean against the pooled prediction for 10 <= C < 30.

Reads ../results/capacity_comparison.npz and calibration_replicas.npz. Run from this folder:
    python residuals_by_capacity.py | tee ../results/residuals_by_capacity_log.txt
"""
import numpy as np
from calibration_replicas import RESULTS, TEMPS


def rms(x):
    return np.sqrt(np.mean(x**2))


def report(index, ref, run):
    tag = f"T{TEMPS[index]}"
    pools = ref[f"caps_seed_{tag}"]
    if index == 1:
        pools = np.concatenate((pools, run["extra_caps"]))
    domain = ref[f"dom_printed_{tag}"]
    predicted = ref[f"printed_{tag}"][domain]
    observed = pools[:, domain]
    forecast = run["predictions"][index][:, domain]
    assert observed.shape[0] == 6 and forecast.shape[0] == 4
    mean = observed.mean(axis=0)
    residual = mean - forecast.mean(axis=0)
    meas_se = observed.std(axis=0, ddof=1) / np.sqrt(len(observed))
    pred_se = forecast.std(axis=0, ddof=1) / np.sqrt(len(forecast))
    print(f"T0={TEMPS[index]}, {len(mean)} settings")
    for label, errors in [("observed", residual), ("measurement floor", meas_se),
                          ("calibration floor", pred_se), ("joint floor", np.hypot(meas_se, pred_se))]:
        print(f"{label}: {100*rms(errors/mean):.4f}% RMS")
    low = predicted < 30
    original = ref[f"meas_{tag}"][domain] - predicted
    print(f"stored measured mean against pooled prediction, 10 <= C < 30: signed mean {original[low].mean():+.4f}, "
          f"mean absolute {np.abs(original[low]).mean():.4f}")
    print("Predicted C | settings | mean signed residual | mean absolute residual | RMS (capacity units)")
    for lo, hi in [(10,30),(30,100),(100,300),(300,np.inf)]:
        differences = residual[(predicted >= lo) & (predicted < hi)]
        print(f"[{lo},{hi}) {len(differences):4d} {differences.mean():+.4f} "
              f"{np.abs(differences).mean():.4f} {rms(differences):.4f}")


if __name__ == "__main__":
    with np.load(RESULTS/"capacity_comparison.npz") as ref, np.load(RESULTS/"calibration_replicas.npz") as run:
        for index in range(len(TEMPS)):
            report(index, ref, run)
