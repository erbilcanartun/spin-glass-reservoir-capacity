"""Effective exponents of the coupling scale and of the crossing rate at finite depth, from stored arrays.

Inputs (no new draws): ../results/crossing_statistics.npz (lattice (2, 4), Gaussian bonds, T0 = 0.3;
four pools of P = 2^20 with seeds [21, seed]) and ../results/models_statistics.npz (four pools of
P = 2^18 per model with seeds [61, model index, seed]), seed = 0..3, at the centre node of the window.

An exponent is the mean change of log(quantity) per log length over the steps n -> n+1, per pool;
printed as mean +/- standard error over the four pools:
 - lattice (2, 4) at T0 = 0.3: crossing-rate exponent over the steps 12..19 and 14..23, their paired
   difference, and the exponent of the slope scale chi0 over the steps 14..23;
 - every model of models_statistics.py except d2 (no finite-temperature spin-glass phase), over the
   late steps (b = 2: 12..19; b = 3: 8..12): theta (exponent of s_n), the measured crossing-rate
   exponent zeta, the geometric value d_s/2 - theta = ln p / (2 ln b) - theta, and its difference
   from the measured zeta.

Run from code/:
    python effective_exponents.py    summary to standard output, saved as ../results/effective_exponents_log.txt
"""
import numpy as np

from models_statistics import late_steps


def slopes(field, b, first, last):
    """Per-pool mean change in log(field) per log length, steps first..last inclusive."""
    values = field[:, first-1:last+1]
    return np.diff(np.log(values), axis=1).mean(axis=1) / np.log(b)


def summary(samples):
    return f"{samples.mean():.6f} +/- {samples.std(ddof=1)/np.sqrt(len(samples)):.6f}"


if __name__ == "__main__":
    with np.load("../results/crossing_statistics.npz") as ref, np.load("../results/models_statistics.npz") as models:
        rate = (ref["pK0"] * ref["absa"])[:, :, 3]
        early = slopes(rate, 2, 12, 19)
        late = slopes(rate, 2, 14, 23)
        print("lattice (2, 4), T0 = 0.3, crossing-rate exponent, steps 12..19:", summary(early))
        print("lattice (2, 4), T0 = 0.3, crossing-rate exponent, steps 14..23:", summary(late))
        print("paired difference, later minus earlier:", summary(late-early))
        print("lattice (2, 4), T0 = 0.3, slope-scale exponent, steps 14..23:", summary(slopes(ref["chi0"][:,:,3], 2, 14, 23)))
        print("per model, late steps: theta, measured zeta, geometric d_s/2 minus theta, difference (geometric minus measured)")
        for index, (name, (b, p)) in enumerate(zip(models["names"], models["lattices"])):
            if name == "d2":
                continue  # no finite-temperature spin-glass phase
            lo, hi = late_steps(b)
            theta = slopes(models["s"][index,:,:,3], b, lo+1, hi)
            rate = models["pK0"][index,:,:,3] * models["absa"][index,:,:,3]
            zeta = slopes(rate, b, lo+1, hi)
            proxy = np.log(p)/(2*np.log(b)) - theta
            print(name, summary(theta), summary(zeta), summary(proxy), summary(proxy-zeta))
