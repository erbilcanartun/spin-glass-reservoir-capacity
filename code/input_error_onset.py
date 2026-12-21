"""Onset of the channel ceiling and statistics of the input-error comparisons, from stored arrays.

Reads ../results/input_error.npz (measurement pools with seeds [33, window, 32768, 0..2]) and
../results/crossing_statistics.npz (pools of 2^20 couplings with seeds [21, 0..3]). Nothing is fitted.
onset: at T0 = 0.3, eps = 0.1, r = 0.01, M = 1024, s = 0.05, the first generation at which the measured
  and the predicted capacity reach 95 % of the ceiling C_max(r), the first generation with coupling
  correlation c_K <= 0.5, and Z, k_* r, Z r / 2, C / C_max and c_K at selected generations.
panels: RMS deviation of the predicted reduction C(r) / C(0) from the measured one for common and
  independent errors (panel (e) of the input-error figure), and the input errors at which measured and
  predicted falling half-maxima are both present (panel (f)).

Run from code/ (a few seconds):
    python input_error_onset.py | tee ../results/input_error_onset_log.txt
"""
import numpy as np

from input_error_thresholds import RESULTS, at_separation, first_hit


def location(grid, value):
    return np.flatnonzero(np.isclose(grid, value)).item()


def onset(run, stats):
    eps, r, m, s = .1, .01, 1024, .05
    iw, ir = location(run["eps"], eps), location(run["rs"], r)
    im, js = location(run["Ms"], m), location(run["s_values"], s)
    gens = run["gens"]
    z = run["Z"][iw]
    resolved = z <= run["N"] / 20
    print("T=.3 eps=.1 r=.01 M=1024 s=.05, Z at k*r=1:", s**2/(m*r**2),
          "Z at nu*r=1 for uniform rate:", 2/r)
    for key in ("meas", "pred"):
        fraction = run[key][iw, :, ir+1, 0, im, js] / run["bound"][ir]
        print(key, "first 95%:", first_hit(gens[resolved], fraction[resolved] >= .95)[1])
    corr = 1 - at_separation(stats["deltas"], stats["D"].mean(axis=0), eps*r)/2
    print("first coupling correlation <= 0.5:", first_hit(stats["n"], corr <= .5)[1])
    print("n   Z   ideal k*r   Z*r/2   measured C/Cmax   predicted C/Cmax   c_K")
    for n in (7, 12, 13, 21, 22, 23):
        i = location(gens, n)
        measured, predicted = [run[key][iw, i, ir+1, 0, im, js] / run["bound"][ir]
                               for key in ("meas", "pred")]
        print(n, *(f"{v:.6g}" for v in (z[i], r*np.sqrt(z[i]*m)/s, z[i]*r/2,
                                          measured, predicted, corr[location(stats["n"], n)])))


def panels(run):
    for it, name in enumerate(("common", "independent")):
        mask = run["domain_"+name]
        measured = run["meas"][:, :, :, it]
        pred = run["pred"][:, :, :, it]
        normalized = measured[:, :, :1] * pred[:, :, 1:] / pred[:, :, :1]
        residual = 1 - normalized[mask] / measured[:, :, 1:][mask]
        print(name, mask.sum(), "panel (e) RMS vs measured (%):", 100*np.sqrt(np.mean(residual**2)))
    js = location(run["s_values"], .2)
    iw = location(run["eps"], .1)
    for im, m in enumerate(run["Ms"]):
        falling = run["edges"][0, :, :, im, :, 1, :]
        paired = np.isfinite(falling).all(axis=-1)
        print("M", m, "paired descending half-maxima, panel (f):", run["rs"][paired[iw, :, js]],
              "all common-error settings (r<=.03):", paired[:,run["rs"] <= .03].sum(),
              "of", paired[:,run["rs"] <= .03].size)
        print("panel (f) measured only:", run["rs"][np.isfinite(falling[iw,:,js,0]) & ~paired[iw,:,js]])


if __name__ == "__main__":
    with np.load(RESULTS/"input_error.npz") as run, np.load(RESULTS/"crossing_statistics.npz") as stats:
        onset(run, stats)
        panels(run)
