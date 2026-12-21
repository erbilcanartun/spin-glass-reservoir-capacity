"""Scale-separation diagnostic for the square-root regime of the capacity.

Uses the stored mean capacities of capacity_comparison.py (meas_*: mean over six pools per window at
T0 = 0.3, three at T0 = 0.5) and the coupling statistics of crossing_statistics.npz and
crossing_statistics_T0.5.npz (four calibration pools); no new disorder.
At each of the seven quadrature nodes of a window the leading, undepleted cusp cutoff
k = (2 nu M)^(1/2) / s (mu = 1/2) is used, with nu the zero rate and A the slope scale per unit input.
A setting of the stored domain of the main comparison (dom_printed_*) lies within the screen at
tolerance tol if max k/A, max nu/k and C/M are all <= tol; both endpoints of a local logarithmic slope
gamma = d ln C / d ln Z between successive generations must lie within the same screen.
Prints, for tol = 0.1, 0.2, 0.3: the number of settings, adjacent pairs, the longest run and the range
of gamma; at T0 = 0.3 the column eps = 0.1, M = 1024, s = 0.8 for n = 14..19 and a uniform-rate
example at n = 14, M = 1024, s = 0.2.

Reads ../results/capacity_comparison.npz, crossing_statistics.npz and crossing_statistics_T0.5.npz.
Run from this folder:
    python square_root_regime.py | tee ../results/square_root_regime_log.txt
"""
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
TOLERANCES = (0.1, 0.2, 0.3)


def summarize(run, stats, tag):
    capacity = run[f"meas_{tag}"]
    domain = run[f"dom_printed_{tag}"]
    z = run[f"Z_{tag}"]
    sizes, noises = run["Ms"], run["s_values"]
    fractions = capacity / sizes[:, None]
    # dt is a relative temperature increment in crossing_statistics.py, dx is the physical input.
    rate = (stats["pK0"] * stats["absa"]).mean(axis=0)
    slope = stats["chi0"].mean(axis=0)
    sharp = np.empty_like(capacity)
    low = np.empty_like(capacity)
    np.testing.assert_array_equal(run["eps"], stats["eps"])
    for iw, eps in enumerate(run["eps"]):
        nodes = slice(iw * len(stats["xg"]), (iw + 1) * len(stats["xg"]))
        jac = eps / (1 + eps * stats["xg"])
        nu = (rate[:, nodes] * jac)[:, :, None, None]
        a = (slope[:, nodes] * jac)[:, :, None, None]
        k = np.sqrt(2 * nu * sizes[:, None]) / noises  # mu=1/2
        sharp[iw] = (k / a).max(axis=1)
        low[iw] = (nu / k).max(axis=1)
    gamma = np.diff(np.log(capacity), axis=1) / np.diff(np.log(z), axis=1)[:, :, None, None]
    print(f"\n{tag}, {domain.sum()} settings in the domain of the main comparison")
    for tol in TOLERANCES:
        good = domain & (sharp <= tol) & (low <= tol) & (fractions <= tol)
        adjacent = good[:, :-1] & good[:, 1:]
        values = gamma[adjacent]
        longest = np.zeros_like(adjacent[:, 0], dtype=int)
        streak = np.zeros_like(longest)
        for at_level in np.moveaxis(adjacent, 1, 0):
            streak = (streak + 1) * at_level
            longest = np.maximum(longest, streak)
        span = f"{values.min():.3f}..{values.max():.3f}" if len(values) else "none"
        print(f"ratio cutoff {tol:.1f}: {good.sum()} points, {len(values)} adjacent pairs, "
              f"longest run {longest.max()} intervals, gamma {span}")
    if tag == "T0.3":
        iw, n = list(run["eps"]).index(0.1), 13
        im, js = list(sizes).index(1024), list(noises).index(0.8)
        print("eps=.1 M=1024 s=.8: n, max(k/A), max(nu/k), C/M, gamma(n,n+1)")
        for level in range(13, 19):
            idx = (iw, level, im, js)
            print(level + 1, *(f"{a[idx]:.3f}" for a in (sharp, low, fractions, gamma)))
        m, s = 1024, 0.2
        u = z[iw, n] / (m * s**2)
        old = (0.66 / run[f"Kbar_{tag}"][n])**2
        print(f"n=14 uniform-rate example: Z={z[iw,n]:.4f} u={u:.5f} "
              f"(0.66/Kbar)^2={old:.6f} divided by s^4={old/s**4:.4f} k/A={np.sqrt(old/u)/s**2:.3f}")


if __name__ == "__main__":
    with np.load(RESULTS / "capacity_comparison.npz") as run:
        for tag, suffix in [("T0.3", ""), ("T0.5", "_T0.5")]:
            with np.load(RESULTS / f"crossing_statistics{suffix}.npz") as stats:
                summarize(run, stats, tag)
