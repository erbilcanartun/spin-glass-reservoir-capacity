"""Comparison of three rules for sharing the read-out between the steps of the features, on stored
measurements; no new disorder and no fitted parameters.

Rules, from hsg.CrossingSpectrum built with the pooled calibration statistics of
crossing_statistics.npz (T0 = 0.3) or crossing_statistics_T0.5.npz and the measured sign kernel
(that of generation 14 for n < 14):
 common  all features have the same variance (capacity(profile=False));
 count   the variance of a feature grows with its number of sign changes, all steps weighted
         equally (capacity(profile=True));
 slope   steps of different slope kept apart (capacity_steps): the crossing prediction, taken from
         the stored arrays.
For each rule the r.m.s. and the largest deviation from the measured means are printed (percent of
the measured value; absolute for the captured fractions of single tones), on
 - the total capacity of capacity_comparison.npz at T0 = 0.3 and 0.5: the stored domain of the main
   comparison (dom_printed_*), its parts below and above 80 % of the ceiling M / (1 + s^2), and the
   settings with Z < 1, Kbar_n >= 10 and measured C >= 10 outside that domain;
 - the captured fractions of single Fourier tones at T0 = 0.3 (domain and stored prediction from
   fourier_targets.npz, measurement without input error from fourier_targets_second_pools.npz), for
   Z >= 5 (also by wave-number band 8-32, 32-128, >= 128) and for 1 <= Z < 5;
 - the reduction of capacity by a common input error at T0 = 0.3 (input_error.npz).

Reads ../results/capacity_comparison.npz, crossing_statistics.npz, crossing_statistics_T0.5.npz,
fourier_targets.npz, fourier_targets_second_pools.npz and input_error.npz (located relative to this
file). Run from this folder:
    python sharing_rules.py | tee ../results/sharing_rules_log.txt
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from hsg import CrossingSpectrum

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load_results(name):
    with np.load(RESULTS / (name + ".npz")) as data:
        return dict(data)


def spectrum_factory(stats):
    density = stats["pK0"].mean(axis=0)
    rate = (stats["pK0"] * stats["absa"]).mean(axis=0)[:, 3]
    sign = 1 - 2 * stats["flip"].mean(axis=0)

    @lru_cache(maxsize=1)
    def spectrum(eps, n):
        iw = np.flatnonzero(stats["eps"] == eps).item()
        g = n - 1
        kg = max(g, 13)
        nodes = []
        for j, (x, weight) in enumerate(zip(stats["xg"], stats["wg"])):
            idx = iw * len(stats["xg"]) + j
            slopes = stats["quant"][g, idx] * eps / (1 + eps*x)
            nodes.append((weight, .5, density[g, idx], slopes))
        sp = CrossingSpectrum(nodes, kernel=(rate[kg]*stats["deltas"], sign[kg]))
        # Exactly the 100 slope classes of the slope-resolved calculation of the paper.
        sp.muS = (sp.mu * sp.nu)[:, None] * (sp.step_w[:, :, None] * sp.step_P).sum(axis=1)
        return sp
    return spectrum


def scores(label, observed, predictions, mask, relative=True):
    y = observed[mask]
    print(f"{label:33} {y.size:5d}", end="")
    for p in predictions:
        delta = p[mask] - y
        if relative:
            delta = 100 * delta / y
        if not np.all(np.isfinite(delta)):
            raise ValueError(f"Missing comparison in {label}")
        print(f"  {np.mean(delta**2)**.5:8.4f}/{np.abs(delta).max():7.4f}", end="")
    print()


def total(run, tag, spectrum):
    y = run["meas_" + tag]
    full = run["printed_" + tag]
    domain = run["dom_printed_" + tag]
    z = run["Z_" + tag][:, :, None, None]
    low = (z < 1) & (run["Kbar_" + tag][None, :, None, None] >= 10) & (y >= 10)
    outputs = [np.full_like(y, np.nan) for _ in range(2)]
    for iw, g, im, js in np.argwhere(domain | low):
        m, s = run["Ms"][im], run["s_values"][js]
        sp = spectrum(run["eps"][iw], g + 1)
        for profile, out in enumerate(outputs):
            out[iw, g, im, js] = sp.capacity(m, s, profile=bool(profile))
    predictions = [*outputs, full]
    near = y >= .8 * run["Ms"][:, None] / (1 + run["s_values"]**2)
    scores(tag + " domain", y, predictions, domain)
    scores(tag + " Z<1 outside domain", y, predictions, low)
    scores(tag + " domain below 80% ceiling", y, predictions, domain & ~near)
    scores(tag + " domain near ceiling", y, predictions, domain & near)


def mode_fraction(sp, m, s, profile):
    factor, _ = sp.profile_solution(m, s, profile)
    power = factor * sp.muS
    h = power / (power + s*s/m)
    return np.average(h, axis=0, weights=sp.w*sp.mu)


def tone(run, second, spectrum):
    y = second["meas"][:, :, 0]  # no input error
    full = run["pred"][:, :, 0]
    outputs = [np.full_like(y, np.nan) for _ in range(2)]
    for iw, ig in np.argwhere(run["gdom"]):
        sp = spectrum(run["eps"][iw], run["gens"][ig])
        for im, m in enumerate(run["Ms"]):
            for js, s in enumerate(run["s_values"]):
                for profile, out in enumerate(outputs):
                    h = mode_fraction(sp, m, s, bool(profile))
                    out[iw, ig, im, js] = np.interp(np.log(run["ks"]), np.log(sp.k), h)
    for name, group in (("tones Z>=5", run["Z"] >= 5), ("tones 1<=Z<5", run["Z"] < 5)):
        select = (run["gdom"] & group)[:, :, None, None, None] & run["kdom"]
        mask = np.broadcast_to(select, y.shape)
        scores(name, y, [*outputs, full], mask, relative=False)
        if name.startswith("tones Z>=5"):
            for lo, hi in ((8, 32), (32, 128), (128, np.inf)):
                band = mask & (run["ks"] >= lo) & (run["ks"] < hi)
                scores(f"  {lo}<=k<{hi}", y, [*outputs, full], band, relative=False)


def reduction(run, spectrum):
    y = run["meas"][:, :, 1:, 0]
    y0 = run["meas"][:, :, :1, 0]
    mask = run["domain_common"]
    outputs = [np.full_like(y, np.nan) for _ in range(2)]
    for iw, ig, im, js in np.argwhere(mask.any(axis=2)):
        sp = spectrum(run["eps"][iw], run["gens"][ig])
        k, rs = sp.k, run["rs"]
        damp = np.exp(-np.minimum((rs[:, None]*k)**2, 700))
        for profile, out in enumerate(outputs):
            h = mode_fraction(sp, run["Ms"][im], run["s_values"][js], bool(profile))
            def integral(weight):
                return 2/np.pi * (np.trapezoid(h*weight*k, np.log(k), axis=-1) + h[0]*k[0])
            c0 = integral(np.exp(-np.minimum((1e-9*k)**2, 700)))
            ratio = integral(damp) * rs * np.sqrt(np.pi) * run["bound"] / c0
            out[iw, ig, :, im, js] = y0[iw, ig, 0, im, js] * ratio
    full = y0 * run["pred"][:, :, 1:, 0] / run["pred"][:, :, :1, 0]
    scores("common input error: reduction", y, [*outputs, full], mask)


if __name__ == "__main__":
    run = load_results("capacity_comparison")
    print("RMS/max vs measured means: common | count | slope. Percent except tone fractions.")
    for tag, filename in (("T0.3", "crossing_statistics"), ("T0.5", "crossing_statistics_T0.5")):
        with np.load(RESULTS / (filename + ".npz")) as stats:
            spectrum = spectrum_factory(dict(stats))
        total(run, tag, spectrum)
        if tag == "T0.3":
            tone(load_results("fourier_targets"), load_results("fourier_targets_second_pools"), spectrum)
            reduction(load_results("input_error"), spectrum)
