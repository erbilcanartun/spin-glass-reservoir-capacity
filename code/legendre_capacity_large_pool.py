"""Additional seeds for the largest pool of legendre_capacity_exact_vs_pool.py.

legendre_capacity_exact_vs_pool.py computes the largest pool (P = 262144) with 2 seeds. This script adds
seeds 2..7 for P = 262144 in window W2 (same seeding rule, inputs, targets and estimator as
legendre_capacity_exact_vs_pool.py) and compares the 8 seeds with the exact lattice and with the pool
P = 32768 (8 seeds).

Printed comparisons, in the form of the exact-lattice comparison of legendre_capacity_exact_vs_pool.py:
  n = 1..7:   |pool(P = 262144) - exact lattice| < max(10 % of lattice, 2 combined s.e.);
  n = 1..14:  |pool(P = 262144) - pool(P = 32768)| < max(10 % of pool(P = 32768), 2 combined s.e.).
Also printed: the total capacity of every seed, the means with standard errors, and the largest
|difference| / combined s.e. between the two pool sizes.

Reads ../results/legendre_capacity_exact_vs_pool.npz, writes ../results/legendre_capacity_large_pool.npz.
Run from code/ after legendre_capacity_exact_vs_pool.py (about 36 minutes with 6 worker processes):
    python legendre_capacity_large_pool.py | tee ../results/legendre_capacity_large_pool_log.txt
"""
import time
from multiprocessing import Pool
import numpy as np
import legendre_capacity_exact_vs_pool as lc

W, P, NEW_SEEDS, WORKERS = "W2", 262144, range(2, 8), 6

if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=2, suppress=True, linewidth=170)
    R = np.load("../results/legendre_capacity_exact_vs_pool.npz")
    with Pool(WORKERS) as mp:
        res = mp.map(lc.pool_task, [(W, P, s) for s in NEW_SEEDS], chunksize=1)
    caps = np.concatenate([R[f"pool_caps_{W}_{P}"], np.array([r[0] for r in res])])      # (8, depth, D)
    tot = caps.sum(axis=2)
    print(f"window {W}, pool P = {P}: total capacity per seed (rows: seeds 0..7; columns: n = 1..14)")
    print(tot)
    m, s = lc.mean_se(tot)
    rm, rs = lc.mean_se(R[f"pool_caps_{W}_32768"].sum(axis=2))
    depth = lc.WINDOWS[W][2]
    tm, ts = map(np.array, zip(*[lc.mean_se(R[f"tree_caps_{W}_{lev}"].sum(axis=1)) for lev in range(1, depth + 1)]))
    print("\nmean ± s.e. over 8 seeds")
    print("P = 262144 :", " ".join(f"{a:5.1f}±{b:<3.1f}" for a, b in zip(m, s)))
    print("P = 32768  :", " ".join(f"{a:5.1f}±{b:<3.1f}" for a, b in zip(rm, rs)))
    print("lattice    :", " ".join(f"{a:5.1f}±{b:<3.1f}" for a, b in zip(tm, ts)))
    d1 = np.abs(m[:depth] - tm); tol1 = np.maximum(0.1 * tm, 2 * np.hypot(s[:depth], ts))
    d2 = np.abs(m - rm); tol2 = np.maximum(0.1 * rm, 2 * np.hypot(s, rs))
    print("\npool P = 262144 vs lattice, within tolerance:", "yes" if np.all(d1 < tol1) else "no", " |diff| =", d1, " tolerance =", tol1)
    print("pool P = 262144 vs P = 32768, within tolerance:", "yes" if np.all(d2 < tol2) else "no", " |diff| =", d2, " tolerance =", tol2)
    print("largest |diff| / combined s.e., P = 262144 vs P = 32768:", np.max(d2 / np.hypot(s, rs)).round(2),
          "at n =", int(np.argmax(d2 / np.hypot(s, rs))) + 1)
    np.savez_compressed("../results/legendre_capacity_large_pool.npz", caps=caps.astype(np.float32))
    print(f"total time {time.time() - t0:.0f} s")
