"""Dependence of the measured total capacity on the number of inputs and on the truncation of the targets.

The total capacity measured in legendre_capacity_exact_vs_pool.py peaks near generation 9-10 (about 61
of M = 64) and then falls to about 50 at generation 14. For memoryless features of one input the
population value of the total capacity over a complete orthonormal set of targets equals the rank of
the centred features (trace of the projector onto their span), so it cannot fall once it has reached
M. Two estimator effects could produce the fall: (i) the finite number of inputs (1200 for training),
(ii) the truncation of the target set at degree 300. This script measures both.

Setting: window W2 (T0 = 0.4, eps = 0.5), pool P = 4096, 8 seeds, M = 64, the estimator of
legendre_capacity_exact_vs_pool.py, number of inputs N = 2400, 4800, 9600, 19200 (split 1/2 train,
1/4 validation, 1/4 test); degrees 1..600, generations 1..14.

Printed: the total capacity by generation in degrees 1..300 and 301..600 for every N. The fall is
reported as an effect of finite N if the capacity at generation 14 (degrees 1..300) increases at every
doubling of N and the drop from the maximum over generations to generation 14 at N = 19200 is at most
half of the drop at N = 2400; the truncation is reported as relevant if degrees 301..600 hold more than
2 units of capacity at generation 14 for N = 19200.

Seeds: inputs [0, N]; pools [2000, N, seed]. Writes ../results/legendre_estimator_sample_size.npz.
Run from code/ (about 15 minutes with 4 worker processes):
    python legendre_estimator_sample_size.py | tee ../results/legendre_estimator_sample_size_log.txt
"""
import time
from multiprocessing import Pool
import numpy as np
import hsg

T0, EPS, P, SEEDS, M, D, DEPTH = 0.4, 0.5, 4096, 8, 64, 600, 14
SIZES = (2400, 4800, 9600, 19200)


def task(args):
    N, seed = args
    x = np.random.default_rng([0, N]).uniform(-1, 1, N)
    Y = hsg.legendre_targets(x, D)
    rng = np.random.default_rng([2000, N, seed])
    F = hsg.pool_features(rng, P, DEPTH, T0 * (1.0 + EPS * x), M)
    return np.array([hsg.capacities(F[g], Y, N // 2, N // 4) for g in range(DEPTH)], dtype=np.float32)


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=1, suppress=True, linewidth=170)
    tasks = [(N, s) for N in SIZES for s in range(SEEDS)]
    with Pool(4) as mp:
        res = dict(zip(tasks, mp.map(task, tasks, chunksize=1)))
    out, low = {}, {}
    print(f"window T0 = {T0}, eps = {EPS}; pool P = {P}; {SEEDS} seeds; M = {M}")
    print("total capacity, degrees 1..300, mean over seeds; columns: generation 1..14")
    for N in SIZES:
        c = np.array([res[N, s] for s in range(SEEDS)])                 # (seed, generation, degree)
        out[f"caps_{N}"] = c
        tot = c[:, :, :300].sum(axis=2)
        low[N] = (tot.mean(axis=0), tot.std(axis=0, ddof=1) / np.sqrt(SEEDS))
        print(f"N = {N:5d}:", low[N][0])
        print("     s.e.:", low[N][1])
    print("\ndegrees 301..600, mean over seeds; columns: generation 1..14")
    for N in SIZES:
        print(f"N = {N:5d}:", out[f"caps_{N}"][:, :, 300:].sum(axis=2).mean(axis=0))
    c14 = np.array([low[N][0][-1] for N in SIZES])
    drop = np.array([low[N][0].max() - low[N][0][-1] for N in SIZES])
    high = out[f"caps_{SIZES[-1]}"][:, -1, 300:].sum(axis=1).mean()
    print("\ncapacity at generation 14 (degrees 1..300) for N =", SIZES, ":", c14)
    print("drop from the maximum over generations to generation 14:", drop)
    finite_n = bool(np.all(np.diff(c14) > 0) and drop[-1] <= 0.5 * drop[0])
    print("fall after the peak is an effect of finite N:", "yes" if finite_n else "no")
    print(f"capacity in degrees 301..600 at generation 14, N = {SIZES[-1]}: {high:.2f} ->",
          "truncation relevant" if high > 2 else "truncation not relevant")
    np.savez_compressed("../results/legendre_estimator_sample_size.npz", **out)
    print(f"total time {time.time() - t0:.0f} s")
