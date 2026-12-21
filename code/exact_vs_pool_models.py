"""Exact lattice against pool for the other bond distributions and lattices, with four times the exact
blocks and twice the pools of exact_vs_pool_models_base.py, on new seeds.

Measured as in exact_vs_pool_models_base.py (same models, depths, window, grid, M, s), with 1024 exact
blocks per model (16 groups of 64; seeds [66, model, block]) and 8 pools of P = 32768 (first 256 members
of each, 32 groups of 64; seeds [67, model, seed]). The larger number of groups fixes the standard
errors of the exact capacities at the shallow levels, which are carried by the few features that
change sign, more precisely than the 4 groups of exact_vs_pool_models_base.py.

Printed per model and level, for both s: exact and pool capacity with standard errors, relative
difference, and OUT for |C_exact - C_pool| > max(10 % of the exact value, 2 combined s.e.). At the end:
the number of the 56 comparisons outside max(10 %, 2 combined s.e.) and outside max(15 %, 3.5 combined
s.e.), with the tolerance of at most 5 % outside the first band and none outside the second; and, for
the four comparisons that lie outside max(10 %, 2 combined s.e.) in exact_vs_pool_models_base.py (d4
level 3 at both s, d26 level 2 at s = 0.2, d26 level 5 at s = 0.05), whether they lie inside here.

Writes ../results/exact_vs_pool_models.npz.
Run from code/ after models_statistics.py (about 22 minutes with 9 worker processes):
    python exact_vs_pool_models.py | tee ../results/exact_vs_pool_models_log.txt
"""
import time
from multiprocessing import Pool
import numpy as np
import hsg
import models_statistics as ms
import exact_vs_pool_models_base as base

NBLK, PSEEDS, CHUNK = 1024, 8, 16
WORKERS = 9
OUTSIDE_IN_BASE = [("d4", 3, 0), ("d4", 3, 1), ("d26", 2, 1), ("d26", 5, 0)]           # (model, level, index of s)


def tree_task(args):
    name, depth, c = args
    im = ms.NAMES.index(name); _, lat, dist, _ = ms.MODELS[im]
    T = base.temps(im)
    out = np.zeros((depth, base.N, CHUNK))
    for k in range(CHUNK):
        blk = hsg.tree_block_g(np.random.default_rng([66, im, c * CHUNK + k]), depth, T, 1, lat, dist)
        for lev in range(1, depth + 1):
            out[lev - 1, :, k] = blk[lev][:, 0]
    return out


def pool_task(args):
    name, depth, seed = args
    im = ms.NAMES.index(name); _, lat, dist, _ = ms.MODELS[im]
    out = np.zeros((depth, base.N, 256))

    def visit(g, i, K):
        out[g - 1, i:i + K.shape[0]] = K[:, :256]

    hsg.pool_columns_g([67, im, seed], base.P, depth, base.temps(im), visit, max(1, 8_000_000 // (base.P * lat[0] * lat[1])), lat, dist)
    return out


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    ttasks = [(n, d, c) for n, d in base.CASES for c in range(NBLK // CHUNK)]
    ptasks = [(n, d, s) for n, d in base.CASES for s in range(PSEEDS)]
    order = sorted(range(len(ttasks)), key=lambda k: -np.prod(ms.MODELS[ms.NAMES.index(ttasks[k][0])][1]) ** ttasks[k][1])
    with Pool(WORKERS) as mp:
        pres = dict(zip(ptasks, mp.map(pool_task, ptasks, chunksize=1)))
        r_ = mp.map(tree_task, [ttasks[k] for k in order], chunksize=1)
    tres = dict(zip([ttasks[k] for k in order], r_))
    print(f"pools and exact blocks done [{time.time() - t0:.0f} s]", flush=True)
    n1 = n2 = ntot = 0; save = {}; inside = {}
    for name, depth in base.CASES:
        Kt = np.concatenate([tres[name, depth, c] for c in range(NBLK // CHUNK)], axis=2)
        Kp = np.concatenate([pres[name, depth, s] for s in range(PSEEDS)], axis=2)
        ct, cp = base.group_caps(Kt), base.group_caps(Kp)
        mt, st = ct.mean(axis=1), ct.std(axis=1, ddof=1) / np.sqrt(ct.shape[1])
        mp_, sp_ = cp.mean(axis=1), cp.std(axis=1, ddof=1) / np.sqrt(cp.shape[1])
        cs = np.sqrt(st ** 2 + sp_ ** 2)
        bad1 = np.abs(mt - mp_) > np.maximum(0.10 * mt, 2.0 * cs); bad2 = np.abs(mt - mp_) > np.maximum(0.15 * mt, 3.5 * cs)
        n1 += int(bad1.sum()); n2 += int(bad2.sum()); ntot += bad1.size
        print(f"\n{name}, exact depth {depth}: level | s = 0.05: exact ± s.e., pool ± s.e., relative difference | s = 0.2: the same")
        for lev in range(depth):
            print(f"  {lev + 1:2d} | " + " | ".join(f"{mt[lev, j]:7.3f} ± {st[lev, j]:.3f}  {mp_[lev, j]:7.3f} ± {sp_[lev, j]:.3f}  {(mp_[lev, j] - mt[lev, j]) / mt[lev, j]:+.3f} {'OUT' if bad1[lev, j] else '   '}" for j in range(2)))
        for (nm, lev, j) in OUTSIDE_IN_BASE:
            if nm == name:
                inside[nm, lev, j] = not bool(bad1[lev - 1, j])
        save[f"exact_{name}"] = ct; save[f"pool_{name}"] = cp
    ok_all = n1 <= 0.05 * ntot and n2 == 0; ok_base = all(inside.values())
    print(f"\n{ntot} comparisons; outside max(10 %, 2 combined s.e.): {n1}; outside max(15 %, 3.5 combined s.e.): {n2}; at most 5 % and none:", "yes" if ok_all else "no")
    print(f"the four comparisons outside in exact_vs_pool_models_base.py, inside here: {inside}; all inside:", "yes" if ok_base else "no")
    np.savez_compressed("../results/exact_vs_pool_models.npz", s_values=base.S_VALUES, **save)
    print(f"total time {time.time() - t0:.0f} s")
