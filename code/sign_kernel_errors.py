"""Statistical error of the measured sign kernel, its collapse over generations and its dependence
on temperature.

The sign kernel S(tau) = <sgn K(x) sgn K(x')> at tau = nu |x - x'| is measured on four independent
calibration pools of 2^20 couplings per temperature (crossing_statistics.py; window centre, 61
separations). This script reads the stored flip probabilities in ../results/crossing_statistics.npz
and ../results/crossing_statistics_T0.5.npz (no new simulation) and prints, for generations 14..24 at
T0 = 0.3 and 0.5 and for tau = 0.1, 0.3, 0.5, 1, 1.5, 2:
  - the kernel of each generation (mean of the four pools) and its standard error over the pools;
  - the spread of the kernel over generations 14..24 (largest minus smallest);
  - the difference between the two temperatures at every generation;
  - the value at zero wave number of the cosine transform, S_hat(0) = 2 int_0^inf S dtau, per
    generation, with its standard error over the pools (integration as in hsg.sign_kernel_correction).
Each pool uses its own crossing rate nu for tau.

Run from code/:
    python sign_kernel_errors.py    summary to standard output, saved as ../results/sign_kernel_errors_log.txt
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
import hsg

RESULTS = "../results"
FILES = {0.3: "crossing_statistics.npz", 0.5: "crossing_statistics_T0.5.npz"}
GENS = range(14, 25)
TAUS = np.array([0.1, 0.3, 0.5, 1.0, 1.5, 2.0])
CENTRE = 3


def kernels(path):
    """S at TAUS and S_hat(0), arrays (pool, generation)."""
    A = np.load(path)
    nu = (A["pK0"] * A["absa"])[:, :, CENTRE]
    S = 1.0 - 2.0 * A["flip"]
    at = np.empty((S.shape[0], len(GENS), len(TAUS))); zero = np.empty((S.shape[0], len(GENS)))
    for ip in range(S.shape[0]):
        for j, g in enumerate(GENS):
            tau = nu[ip, g - 1] * A["deltas"]
            at[ip, j] = PchipInterpolator(np.concatenate([[0.0], tau]), np.concatenate([[1.0], S[ip, g - 1]]))(TAUS)
            zero[ip, j] = 1.0 + float(hsg.sign_kernel_correction(np.array([0.0]), tau, S[ip, g - 1])[0])
    return at, zero


def mean_se(a):
    return a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])


def main():
    np.set_printoptions(precision=4, suppress=True, linewidth=160)
    mean = {}
    for T0, name in FILES.items():
        at, zero = kernels(f"{RESULTS}/{name}")
        m, se = mean_se(at); mz, sez = mean_se(zero); mean[T0] = m
        print(f"\n=== T0 = {T0}: four pools; tau = {TAUS} ===")
        for j, g in enumerate(GENS):
            print(f"  n = {g}: S = {m[j]}  s.e. = {se[j]}  S_hat(0) = {mz[j]:.4f} +- {sez[j]:.4f}")
        print(f"  largest standard error of S over pools: {se.max():.5f}")
        print(f"  spread over generations 14..24 at each tau: {m.max(axis=0) - m.min(axis=0)} (largest {np.ptp(m, axis=0).max():.4f})")
        print(f"  S_hat(0): {mz.min():.3f} to {mz.max():.3f} over generations 14..24; largest standard error {sez.max():.4f}")
    d = mean[0.5] - mean[0.3]
    print("\n=== difference T0 = 0.5 minus T0 = 0.3 at the same generation ===")
    for j, g in enumerate(GENS):
        print(f"  n = {g}: {d[j]}")
    print(f"  largest |difference|: {np.abs(d).max():.4f}; mean over generations at each tau: {d.mean(axis=0)}")


if __name__ == "__main__":
    main()
