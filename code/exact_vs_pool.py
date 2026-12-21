"""Exact blocks against pools, and two pool sizes. Gaussian bonds on the (2, 4) lattice, eps = 0.3,
M = 64, five additive read-out noises s = 0.05 .. 0.8.

exact      T0 = 0.3, n = 1..5, 128 midpoints. 1024 independent exact blocks (hsg.tree_block; 16 groups
           of 64; seeds [5077, group, index]) against eight pools of P = 32768 (seeds [5078, 0, P, seed]).
           Tolerance: at most 5 % of the comparisons outside max(10 % of exact, 2 combined SE), none
           outside max(15 %, 3.5 combined SE). Capacities below one are included.
pool size  T0 = 0.5, 256 midpoints, n = 12..14, no input error. Four independent pools at each of
           P = 32768 and 131072 on identical grids (seeds [5078, 1, P, seed]); the calibration gives 4
           to 11 crossings per feature here (below 256/20). Every noise and depth is compared.
           Tolerance (as for the pool sizes in pool_size_T03.py): absolute mean signed relative shift
           <= 1.5 % and at most 5 % of the comparisons outside max(4 % of smaller-pool mean, 3
           combined SE).
In both cases the pool SE uses whole independent pools; four groups of 64 features per pool.
Printed per generation: both means, the relative differences and the combined SE; then whether the
comparison lies within its tolerance, the number of comparisons outside, and the mean signed, r.m.s.
and largest relative difference. The comparisons apply to the settings computed here only.

Writes ../results/exact_vs_pool.npz.
Run from code/ (four worker processes):  python exact_vs_pool.py | tee ../results/exact_vs_pool_log.txt
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import hsg

NOISE = np.array([.05, .1, .2, .4, .8])
M = 64
RES = "../results"


def temperatures(center, count):
    return center * (1 + .3 * ((2 * np.arange(count) + 1) / count - 1))


def exact_group(group):
    temps = temperatures(.3, 128)
    features = np.empty((5, len(temps), M))
    for index in range(M):
        rng = np.random.default_rng([5077, group, index])
        levels = hsg.tree_block(rng, 5, temps, keep=1)
        for level, couplings in levels.items():
            features[level-1, :, index] = np.tanh(couplings[:, 0])
    return np.array([hsg.noisy_capacity(f, NOISE) for f in features])


def pool_sample(task):
    case, size, seed = task
    temps = temperatures(.3, 128) if case == 0 else temperatures(.5, 256)
    levels = range(1, 6) if case == 0 else range(12, 15)
    features = {n: np.empty((len(temps), 4*M)) for n in levels}

    def visit(n, start, K):
        if n in features:
            features[n][start:start+len(K)] = np.tanh(K[:, :4*M])

    hsg.pool_columns([5078, case, size, seed], size, max(levels), temps, visit, 4)
    return np.array([np.mean([hsg.noisy_capacity(g, NOISE)
                              for g in np.split(features[n], 4, axis=1)], axis=0)
                     for n in levels])


def compare(reference, other, case):
    ref, measured = reference.mean(axis=0), other.mean(axis=0)
    se = np.sqrt(reference.var(axis=0, ddof=1)/len(reference)
                 + other.var(axis=0, ddof=1)/len(other))
    difference = measured - ref
    rel = difference / ref
    for i, row in enumerate(rel):
        print(f"n={(1 if case == 'exact' else 12)+i} reference={ref[i]} other={measured[i]} relative={row} combined_SE={se[i]}")
    if case == "exact":
        outside = abs(difference) > np.maximum(.10*ref, 2*se)
        wide = abs(difference) > np.maximum(.15*ref, 3.5*se)
        within = outside.mean() <= .05 and not wide.any()
        print("outside wider tolerance", wide.sum())
    else:
        outside = abs(difference) > np.maximum(.04*ref, 3*se)
        within = abs(rel.mean()) <= .015 and outside.mean() <= .05
    print(case, "| within tolerance: yes |" if within else "| within tolerance: no |", "outside", outside.sum(), "of", rel.size,
          "signed mean", rel.mean(), "RMS", np.sqrt(np.mean(rel**2)), "max abs", abs(rel).max())


if __name__ == "__main__":
    np.set_printoptions(precision=5)
    with ProcessPoolExecutor(max_workers=4) as workers:
        exact = np.array(list(workers.map(exact_group, range(16))))
        datasets = []
        for case, size, count in [(0, 32768, 8), (1, 32768, 4), (1, 131072, 4)]:
            tasks = [(case, size, seed) for seed in range(count)]
            datasets.append(np.array(list(workers.map(pool_sample, tasks))))
    shallow, small, large = datasets
    np.savez_compressed(f"{RES}/exact_vs_pool.npz", noise=NOISE, exact=exact, shallow=shallow,
                        small=small, large=large)
    compare(exact, shallow, "exact")
    compare(small, large, "pool size")
