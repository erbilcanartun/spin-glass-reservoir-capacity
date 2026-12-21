"""Memoryless feature families of a scalar input x, used as references for the spin-glass features.

Every feature is bounded by 1 in absolute value on the range it is evaluated on, like the spin-glass
feature tanh K (an equilibrium correlation), so that the same read-out noise s means the same thing for
all families. Also two closed forms for the capacity of random steps and of random Fourier features.
Used by feature_families.py.
"""
import numpy as np
from numpy.polynomial import legendre


# ---------------------------------------------------------------- feature families
def steps(rng, x, M):
    """sign(x - c), c uniform on [-1, 1]: one sign change per feature (the limit of a steep tanh node)."""
    return np.sign(x[:, None] - rng.uniform(-1.0, 1.0, M)[None, :])


def random_tanh(rng, x, M, gain):
    """tanh(w x + b), w and b uniform on [-gain, gain]: one hidden layer of a random network."""
    w, b = rng.uniform(-gain, gain, M), rng.uniform(-gain, gain, M)
    return np.tanh(x[:, None] * w[None, :] + b[None, :])


def random_fourier(rng, x, M, omega):
    """cos(w x + phi), w ~ N(0, omega^2), phi uniform: random Fourier features of the Gaussian kernel
    exp(-omega^2 (x - x')^2 / 2) / 2 (Rahimi and Recht 2007)."""
    w, phi = omega * rng.standard_normal(M), rng.uniform(0.0, 2.0 * np.pi, M)
    return np.cos(x[:, None] * w[None, :] + phi[None, :])


def legendre_features(x, M, A=1.0):
    """Legendre polynomials P_1 .. P_M of x / A (|P_k| <= 1 for |x| <= A; no seed)."""
    return legendre.legvander(x / A, M)[:, 1:]


def deep_tanh(rng, x, width, depths, sw=2.5, sb=0.3):
    """Random tanh network of the given width with a scalar input (Poole et al. 2016): h_1 = w x + b,
    h_{l+1} = W tanh(h_l) + b, entries of W ~ N(0, sw^2 / width), w ~ N(0, sw^2), b ~ N(0, sb^2).
    Returns {depth: activations tanh(h_depth), shape (len(x), width)} for the depths asked."""
    h = x[:, None] * (sw * rng.standard_normal(width))[None, :] + sb * rng.standard_normal(width)[None, :]
    out = {}
    for d in range(1, max(depths) + 1):
        a = np.tanh(h)
        if d in depths:
            out[d] = a
        h = a @ (sw / np.sqrt(width) * rng.standard_normal((width, width))) + sb * rng.standard_normal(width)[None, :]
    return out


def sign_changes(F):
    """Mean number of sign changes per feature along the rows (inputs in increasing order)."""
    return float(np.mean(np.sum(np.signbit(F[1:]) != np.signbit(F[:-1]), axis=0)))


# ---------------------------------------------------------------- closed forms
def steps_closed(M, s):
    """Capacity of M random steps sign(x - c) at read-out noise s: (C + 1/2)^2 s^2 = M - C.
    (Kernel 1 - |x - x'|, centred eigenvalues 4 / (j pi)^2, standard random-matrix equivalent.)"""
    a, b, c = s * s, s * s + 1.0, 0.25 * s * s - M
    return (-b + np.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)


def rff_occupancy(M, s, omega, L=2.0):
    """Capacity of M random Fourier features cos(w x + phi), w ~ N(0, omega^2), on a window of length L.
    A band dw holds (L / pi) dw functions and M p(w) dw features of variance 1/2; n(w) = M p(w) pi / L
    features per function. Random-matrix equivalent inside a band: captured fraction
    c = [(n + 1 + 2 s^2) - sqrt((n + 1 + 2 s^2)^2 - 4 n)] / 2; C = (L / pi) int c dw - c(0) / 2."""
    w = np.linspace(0.0, 12.0 * omega, 200001)
    n = M * 2.0 / (omega * np.sqrt(2.0 * np.pi)) * np.exp(-w ** 2 / (2.0 * omega ** 2)) * np.pi / L
    b = n + 1.0 + 2.0 * s * s
    c = 0.5 * (b - np.sqrt(b * b - 4.0 * n))
    return float(L / np.pi * np.sum(0.5 * (c[1:] + c[:-1]) * np.diff(w)) - 0.5 * c[0])
