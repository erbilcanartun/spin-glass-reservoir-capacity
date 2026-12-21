"""Capacities of unit-variance reference features, for comparison with the spin-glass ceilings.

No input error, M = 1024, s = 0.2: one unit-variance linear feature, unit-variance orthogonal
families (M / (1 + s^2)), and the prefix of ordinary Legendre polynomials P_1..P_M (variance
1 / (2j + 1)). Common input error r = 0.01, s = 0.05: the first M nonconstant unit-variance cosines
on the input grid of controls.families (N = 8192, padding 1024), against the channel ceiling
C_max(r) and against the continuous Gaussian evaluation of the cosine sum. No random draws.

Run from this folder (a few seconds):
    python unit_variance_references.py | tee ../results/unit_variance_references_log.txt
"""

import numpy as np

import hsg


def main():
    features = 1024
    degrees = np.arange(1, features + 1)
    readout_noise = 0.2
    print("Zero input error, s=0.2")
    print(f"  Unit-variance linear: {1 / (1 + readout_noise**2):.8f}")
    print(f"  Unit-variance orthogonal families: {features / (1 + readout_noise**2):.8f}")
    raw_legendre = np.sum(1 / (1 + (2 * degrees + 1) * readout_noise**2))
    print(f"  Ordinary Legendre prefix: {raw_legendre:.8f}")

    grid_size, padding = 8192, 1024
    input_error, readout_noise = 0.01, 0.05
    spacing = 2 / grid_size
    x = -1 + spacing * (np.arange(-padding, grid_size + padding) + 0.5)
    k = np.pi * degrees / 2
    cosines = np.sqrt(2) * np.cos((x[:, None] + 1) * k)
    moments = hsg.NoisyTemperature(cosines, padding)
    actual, conditional = moments.moments(hsg.noise_weights(input_error, spacing))
    capacity = hsg.noise_capacity_blocks(actual, conditional, [features], [readout_noise])[0].item()
    continuum = np.exp(-(k * input_error) ** 2).sum() / (1 + readout_noise**2)
    ceiling = hsg.precision_bound(input_error, grid_size)
    print("Shared input error r=0.01, s=0.05")
    print(f"  Channel ceiling: {ceiling:.8f}")
    print(f"  Unit-variance cosine: {capacity:.8f} ({capacity / ceiling:.8f} of ceiling)")
    print(f"  Continuous Gaussian evaluation of cosine sum: {continuum:.8f}")


if __name__ == "__main__":
    main()
