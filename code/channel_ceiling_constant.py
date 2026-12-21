"""Constant of the closed form of the channel ceiling.

For a uniform input on [-1, 1] and a Gaussian input error of relative size r,
    C_max + 1 = (1 / (2 r sqrt(pi))) * Int dx' W_{r/sqrt2}(x') / W_r(x'),   W_c(x') = P(|x' + c xi| < 1).
For r << 1 the ratio is 1 inside the window and 0 outside, except near each end, where
W_c(x') ~ N((1 - |x'|) / c) (N: standard normal distribution function). Each end adds r * c1 with
    c1 = Int_{-inf}^{0} N(sqrt2 t) / N(t) dt + Int_{0}^{inf} [N(sqrt2 t) / N(t) - 1] dt,
so that C_max = 1 / (r sqrt(pi)) + c1 / sqrt(pi) - 1.
This script evaluates c1 and compares the closed form with hsg.precision_bound_continuum (the direct
numerical evaluation). No random numbers. Run from code/ (a few seconds):
    python channel_ceiling_constant.py | tee ../results/channel_ceiling_constant_log.txt
"""
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

import hsg


def ratio(t):
    return np.exp(norm.logcdf(np.sqrt(2.0) * t) - norm.logcdf(t))


a = quad(ratio, -30, 0, epsabs=1e-12)[0]
b = quad(lambda t: ratio(t) - 1.0, 0, 30, epsabs=1e-12)[0]
c1 = a + b
const = c1 / np.sqrt(np.pi) - 1.0
print(f"c1 = {a:.6f} + {b:.6f} = {c1:.6f};  C_max = 1/(r sqrt(pi)) {const:+.5f}")
print("   r     closed form   hsg.precision_bound_continuum   difference")
for r in (0.003, 0.01, 0.03, 0.1, 0.3):
    closed = 1.0 / (r * np.sqrt(np.pi)) + const
    direct = float(hsg.precision_bound_continuum(r))
    print(f"{r:6.3f}   {closed:10.4f}   {direct:10.4f}   {closed - direct:+.1e}")
