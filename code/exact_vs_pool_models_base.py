"""Exact lattice against pool for the other bond distributions and lattices, at the depth that can
be reached (the comparison of legendre_capacity_exact_vs_pool.py for these models).

Models and depth of the exact blocks ((b p)^depth independent bonds per block, at most 2.1 million):
    pmJ (2, 4) +-1: 7;   d4 (2, 8): 5;   b3 (3, 9): 4;   b3pmJ (3, 9) +-1: 4;   d26 (2, 3): 8.
Setting: T0 of each model from models_statistics.py, wide window eps = 0.5 (T from 0.5 T0 to 1.5 T0, inside
the spin-glass phase), grid of N = 128 inputs; features tanh K of 256 independent blocks at every
level 1..depth (the first sub-block of that level in each of 256 exact blocks), in 4 groups of
M = 64; capacity C = tr[S (S + s^2)^-1] at s = 0.05 and 0.2 on the same grid (hsg.noisy_capacity).
Pool: P = 32768, same temperatures, 4 seeds, first 256 members of each (16 groups of 64).
Seeds: exact blocks [63, model, block]; pools [64, model, seed].

Printed per model and level, for both s: exact and pool capacity with standard errors from the spread
between groups; a comparison with |C_exact - C_pool| > max(10 % of C_exact, 2 combined standard
errors) is marked OUT (the tolerance of the exact-lattice comparison in
legendre_capacity_exact_vs_pool.py), and the number of such comparisons is printed at the end. Also
printed: the fraction of couplings that are exactly zero (+-1 bonds) and the r.m.s. coupling on both
sides.

Writes ../results/exact_vs_pool_models_base.npz (capacity of every group, exact and pool, per model).
Run from code/ after models_statistics.py (about 6 minutes with 9 worker processes):
    python exact_vs_pool_models_base.py | tee ../results/exact_vs_pool_models_base_log.txt
"""
import time
from multiprocessing import Pool
import numpy as np
import hsg
import models_statistics as ms

CASES = [("pmJ", 5), ("d4", 3), ("b3", 3), ("b3pmJ", 3), ("d26", 6)] if ms.DRY else [("pmJ", 7), ("d4", 5), ("b3", 4), ("b3pmJ", 4), ("d26", 8)]
EPS_X, N, M, NBLK, P, PSEEDS = 0.5, 128, 64, 256, 32768, 4
S_VALUES = np.array([0.05, 0.2])
CHUNK = 16
WORKERS = 9
X = -1.0 + (2.0 * np.arange(N) + 1.0) / N


def temps(im):
    return float(np.load(f"{ms.OUT}/models_statistics.npz")["T0"][im]) * (1.0 + EPS_X * X)


def tree_task(args):
    name, depth, c = args
    im = ms.NAMES.index(name); _, lat, dist, _ = ms.MODELS[im]
    T = temps(im)
    out = np.zeros((depth, N, CHUNK))
    for k in range(CHUNK):
        blk = hsg.tree_block_g(np.random.default_rng([63 + ms.SEED_SHIFT, im, c * CHUNK + k]), depth, T, 1, lat, dist)
        for lev in range(1, depth + 1):
            out[lev - 1, :, k] = blk[lev][:, 0]
    return out


def pool_task(args):
    name, depth, seed = args
    im = ms.NAMES.index(name); _, lat, dist, _ = ms.MODELS[im]
    out = np.zeros((depth, N, NBLK))

    def visit(g, i, K):
        out[g - 1, i:i + K.shape[0]] = K[:, :NBLK]

    hsg.pool_columns_g([64 + ms.SEED_SHIFT, im, seed], P, depth, temps(im), visit, max(1, 8_000_000 // (P * lat[0] * lat[1])), lat, dist)
    return out


def group_caps(K):
    """K: (depth, N, blocks). Returns (depth, groups, s): capacity of every group of M blocks."""
    ng = K.shape[2] // M
    return np.array([[hsg.noisy_capacity(np.tanh(K[lev][:, j * M:(j + 1) * M]), S_VALUES) for j in range(ng)] for lev in range(K.shape[0])])


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    ttasks = [(n, d, c) for n, d in CASES for c in range(NBLK // CHUNK)]
    ptasks = [(n, d, s) for n, d in CASES for s in range(PSEEDS)]
    order = sorted(range(len(ttasks)), key=lambda k: -np.prod(ms.MODELS[ms.NAMES.index(ttasks[k][0])][1]) ** ttasks[k][1])
    with Pool(WORKERS) as mp:
        pres = dict(zip(ptasks, mp.map(pool_task, ptasks, chunksize=1)))
        print(f"pools done [{time.time() - t0:.0f} s]", flush=True)
        r_ = mp.map(tree_task, [ttasks[k] for k in order], chunksize=1)
    tres = dict(zip([ttasks[k] for k in order], r_))
    print(f"exact blocks done [{time.time() - t0:.0f} s]", flush=True)
    nbad = ntot = 0; save = {}
    for name, depth in CASES:
        Kt = np.concatenate([tres[name, depth, c] for c in range(NBLK // CHUNK)], axis=2)       # (depth, N, 256)
        Kp = np.concatenate([pres[name, depth, s] for s in range(PSEEDS)], axis=2)            # (depth, N, 1024)
        ct, cp = group_caps(Kt), group_caps(Kp)
        mt, st = ct.mean(axis=1), ct.std(axis=1, ddof=1) / np.sqrt(ct.shape[1])
        mp_, sp_ = cp.mean(axis=1), cp.std(axis=1, ddof=1) / np.sqrt(cp.shape[1])
        tol = np.maximum(0.10 * mt, 2.0 * np.sqrt(st ** 2 + sp_ ** 2))
        bad = np.abs(mt - mp_) > tol
        nbad += int(bad.sum()); ntot += bad.size
        print(f"\n{name}, exact depth {depth} ({np.prod(ms.MODELS[ms.NAMES.index(name)][1]) ** depth} bonds per block):"
              " level | s = 0.05: exact ± s.e., pool ± s.e. | s = 0.2: the same | exactly zero couplings: exact, pool | r.m.s. coupling: exact, pool")
        for lev in range(depth):
            print(f"  {lev + 1:2d} | {mt[lev, 0]:7.3f} ± {st[lev, 0]:.3f}  {mp_[lev, 0]:7.3f} ± {sp_[lev, 0]:.3f} {'OUT' if bad[lev, 0] else '   '}"
                  f" | {mt[lev, 1]:7.3f} ± {st[lev, 1]:.3f}  {mp_[lev, 1]:7.3f} ± {sp_[lev, 1]:.3f} {'OUT' if bad[lev, 1] else '   '}"
                  f" | {np.mean(Kt[lev] == 0):.4f} {np.mean(Kp[lev] == 0):.4f} | {np.sqrt(np.mean(Kt[lev] ** 2)):.3f} {np.sqrt(np.mean(Kp[lev] ** 2)):.3f}")
        save[f"exact_{name}"] = ct; save[f"pool_{name}"] = cp
    ok = nbad == 0
    print(f"\n{ntot} comparisons, outside max(10 %, 2 combined s.e.): {nbad}; all within:", "yes" if ok else "no")
    np.savez_compressed(f"{ms.OUT}/exact_vs_pool_models_base.npz", s_values=S_VALUES, eps=EPS_X, N=N, **save)
    print(f"total time {time.time() - t0:.0f} s")
