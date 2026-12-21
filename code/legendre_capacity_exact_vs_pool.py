"""Capacity against length scale on the exact hierarchical lattice, and the pool compared with it.

Setting: Ising spin glass, d = 3, b = 2 hierarchical lattice, J ~ N(0, 1). Input x ~ U[-1, 1] sets the
temperature T = T0 (1 + eps x). Feature = terminal correlation tanh K^(n) of an isolated block of
generation n. M = 64 features, linear readout, capacity summed over Legendre degrees 1..300.

Compared, with identical inputs, targets and estimator:
  tree : M independent exact blocks (8^n independent bonds each), n = 1..7 (window W2), 1..6 (W1);
  pool : P couplings rewired at random every generation, M of them read out, P = 64 .. 262144.
Windows: W1 = (T0 0.3, eps 0.3), T in [0.21, 0.39];  W2 = (T0 0.4, eps 0.5), T in [0.2, 0.6].
Both lie inside the spin-glass phase (T_c is computed below).
Two temperatures T0 = 0.3 and T0 (1 + 1e-4): stiffness exponent y_n and chaos exponent zeta_n per
generation from 1024 exact blocks of depth 9 (jackknife over 16 blocks of samples) and from three pools
of 2 000 000 couplings (generations 1..20).

Printed comparisons:
  growth          on the exact lattice, the capacity at the deepest level is at least twice the
                  level-1 value and increases from level 3 on (each window);
  capacity        at every level the tree and the pool with P = 32768 (8 seeds) differ by less than
                  max(10 % of the tree value, 2 combined standard errors) (each window);
  chaos exponent  zeta_n on the exact lattice agrees with the pool value within 3 standard errors for
                  n >= 3.
The last line states whether the growth holds in both windows and whether the pool agrees with the
exact lattice in capacity (both windows) and chaos exponent.
Also printed: the bracket of T_c, the total capacity by generation for every pool size, and a null
control (deepest tree level, inputs permuted).

Seeds: inputs 0; tree blocks [7, window, sample]; pools [1000, window, P, seed]; two-temperature
tree [9, sample]; two-temperature pool [11, seed]. Group-to-group spread is over disjoint sets of
64 independent blocks (tree) or over pool seeds.
Writes ../results/legendre_capacity_exact_vs_pool.npz.
Run from code/ (about 1.8 hours with 8 worker processes):
    python legendre_capacity_exact_vs_pool.py | tee ../results/legendre_capacity_exact_vs_pool_log.txt
"""
import time
from multiprocessing import Pool
import numpy as np
import hsg

N, NTR, NVA = 2400, 1200, 600
M, D = 64, 300
WINDOWS = {"W1": (0.3, 0.3, 6, 512), "W2": (0.4, 0.5, 7, 256)}   # T0, eps, tree depth, tree samples
POOL_DEPTH = 14
POOL_SIZES = {64: 8, 512: 8, 4096: 8, 32768: 8, 262144: 2}       # P: number of seeds
EDGES = np.concatenate([[0.0], np.geomspace(1e-3, 2.0, 41)])
TWO_T = dict(T0=0.3, delta=1e-4, tree_depth=9, tree_samples=1024, pool_P=2_000_000, pool_depth=20,
             pool_seeds=3)
WORKERS = 8

X = np.random.default_rng(0).uniform(-1, 1, N)
Y = hsg.legendre_targets(X, D)


def temperatures(w):
    T0, eps = WINDOWS[w][:2]
    return T0 * (1.0 + eps * X)


def tree_task(args):
    w, s = args
    depth, samples = WINDOWS[w][2:]
    keep = int(np.ceil(512 / samples))
    rng = np.random.default_rng([7, list(WINDOWS).index(w), s])
    blk = hsg.tree_block(rng, depth, temperatures(w), keep)
    return {lev: np.tanh(v).astype(np.float32) for lev, v in blk.items()}


def pool_task(args):
    w, P, seed = args
    rng = np.random.default_rng([1000, list(WINDOWS).index(w), P, seed])
    F = hsg.pool_features(rng, P, POOL_DEPTH, temperatures(w), min(P, 512))
    caps = np.array([hsg.capacities(F[g][:, :M], Y, NTR, NVA) for g in range(POOL_DEPTH)], dtype=np.float32)
    corr = np.array([hsg.feature_correlation(F[g], X, EDGES) for g in range(POOL_DEPTH)], dtype=np.float32)
    return caps, corr


def two_t_tree_task(s):
    rng = np.random.default_rng([9, s])
    acc, _ = hsg.tree_two_temperature_sums(rng, TWO_T["tree_depth"], TWO_T["T0"], TWO_T["delta"])
    return acc


def two_t_pool_task(seed):
    rng = np.random.default_rng([11, seed])
    return hsg.pool_two_temperature(rng, TWO_T["pool_P"], TWO_T["pool_depth"], TWO_T["T0"], TWO_T["delta"])


def mean_se(a, axis=0):
    a = np.asarray(a, dtype=float)
    return a.mean(axis=axis), a.std(axis=axis, ddof=1) / np.sqrt(a.shape[axis])


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True, linewidth=160)
    print(f"inputs {N} (train {NTR}, validation {NVA}, test {N - NTR - NVA}); M = {M}; Legendre degrees 1..{D}")
    print(f"unit check, max |tanh K' - brute-force correlation|: {hsg.check_unit():.2e}")
    lo, hi = hsg.critical_temperature()
    print(f"T_c bracket from the pool flow (P = 1e6, seed 5): [{lo:.5f}, {hi:.5f}]", flush=True)
    out = {"x": X, "edges": EDGES}

    with Pool(WORKERS) as mp:
        # ---- two temperatures: stiffness and chaos exponents, tree and pool
        accs = np.array(mp.map(two_t_tree_task, range(TWO_T["tree_samples"]), chunksize=4))
        # jackknife over 16 blocks of samples for the error of zeta_n and y_n
        nb = 16
        blocks = accs.reshape(nb, -1, *accs.shape[1:]).sum(axis=1)
        D_all, s_all = hsg.distance_from_sums(blocks.sum(axis=0))
        zeta_tree = 0.5 * np.log2(D_all[1:] / D_all[:-1]); y_tree = np.log2(s_all[1:] / s_all[:-1])
        jz, jy = [], []
        for k in range(nb):
            Dk, sk = hsg.distance_from_sums(blocks.sum(axis=0) - blocks[k])
            jz.append(0.5 * np.log2(Dk[1:] / Dk[:-1])); jy.append(np.log2(sk[1:] / sk[:-1]))
        zeta_tree_se = np.sqrt((nb - 1) * np.var(jz, axis=0)); y_tree_se = np.sqrt((nb - 1) * np.var(jy, axis=0))
        pres = mp.map(two_t_pool_task, range(TWO_T["pool_seeds"]))
        Dp = np.array([p[0] for p in pres]); sp = np.array([p[1] for p in pres])
        zeta_pool, zeta_pool_se = mean_se(0.5 * np.log2(Dp[:, 1:] / Dp[:, :-1]))
        y_pool, y_pool_se = mean_se(np.log2(sp[:, 1:] / sp[:, :-1]))
        print(f"\ntwo temperatures T0 = {TWO_T['T0']}, delta = {TWO_T['delta']}  [{time.time() - t0:.0f} s]")
        print("generation n -> n+1, n =", np.arange(1, TWO_T["tree_depth"]))
        print("zeta tree :", zeta_tree, "\n      s.e.:", zeta_tree_se)
        print("zeta pool :", zeta_pool[:TWO_T['tree_depth'] - 1], "\n      s.e.:", zeta_pool_se[:TWO_T['tree_depth'] - 1])
        print("y    tree :", y_tree, "\n      s.e.:", y_tree_se)
        print("y    pool :", y_pool[:TWO_T['tree_depth'] - 1])
        print("pool, late generations (n = 15..19): zeta", zeta_pool[14:], " y", y_pool[14:], flush=True)
        out.update(zeta_tree=zeta_tree, zeta_tree_se=zeta_tree_se, y_tree=y_tree, y_tree_se=y_tree_se,
                   zeta_pool=zeta_pool, zeta_pool_se=zeta_pool_se, y_pool=y_pool, y_pool_se=y_pool_se,
                   D_tree=D_all, D_pool=Dp.mean(axis=0))

        # ---- pools
        tasks = [(w, P, s) for w in WINDOWS for P, ns in POOL_SIZES.items() for s in range(ns)]
        tasks.sort(key=lambda t: -t[1])
        res = dict(zip(tasks, mp.imap(pool_task, tasks, chunksize=1)))
        for w in WINDOWS:
            for P, ns in POOL_SIZES.items():
                caps = np.array([res[w, P, s][0] for s in range(ns)])          # (seed, depth, D)
                out[f"pool_caps_{w}_{P}"] = caps
                out[f"pool_corr_{w}_{P}"] = np.mean([res[w, P, s][1] for s in range(ns)], axis=0)
        print(f"\npools done [{time.time() - t0:.0f} s]", flush=True)

        # ---- exact lattice
        feats = {}
        for w, (T0, eps, depth, samples) in WINDOWS.items():
            blks = mp.map(tree_task, [(w, s) for s in range(samples)], chunksize=1)
            for lev in range(1, depth + 1):
                feats[w, lev] = np.concatenate([b[lev] for b in blks], axis=1)
            print(f"tree {w} done [{time.time() - t0:.0f} s]", flush=True)

    perm = np.random.default_rng(1).permutation(N)
    checks = {}
    for w, (T0, eps, depth, samples) in WINDOWS.items():
        print(f"\n=== window {w}: T0 = {T0}, eps = {eps}; total capacity (degrees 1..{D}), mean ± s.e. ===")
        tree_m, tree_s = [], []
        caps_tree = {}
        for lev in range(1, depth + 1):
            F = feats[w, lev]
            groups = F.shape[1] // M
            c = np.array([hsg.capacities(F[:, g * M:(g + 1) * M], Y, NTR, NVA) for g in range(groups)])
            caps_tree[lev] = c
            out[f"tree_caps_{w}_{lev}"] = c.astype(np.float32)
            out[f"tree_corr_{w}_{lev}"] = hsg.feature_correlation(F, X, EDGES)
            out[f"tree_feat_{w}_{lev}"] = F[:, :64]
            m, s = mean_se(c.sum(axis=1)); tree_m.append(m); tree_s.append(s)
        null = np.array([hsg.capacities(feats[w, depth][perm][:, g * M:(g + 1) * M], Y, NTR, NVA).sum()
                         for g in range(feats[w, depth].shape[1] // M)])
        print("level n:           " + "".join(f"{n:>11d}" for n in range(1, POOL_DEPTH + 1)))
        print(f"tree ({feats[w, 1].shape[1] // M}/{feats[w, depth].shape[1] // M} groups) "
              + "".join(f"{m:6.1f}±{s:<4.1f}" for m, s in zip(tree_m, tree_s)))
        pm = {}
        for P, ns in POOL_SIZES.items():
            tot = out[f"pool_caps_{w}_{P}"].sum(axis=2)
            m, s = mean_se(tot); pm[P] = (m, s)
            print(f"pool P={P:<7d}({ns})  " + "".join(f"{a:6.1f}±{b:<4.1f}" for a, b in zip(m, s)))
        print(f"null control (deepest tree level, inputs permuted): {null.mean():.2f} ± {null.std(ddof=1):.2f}")
        tree_m, tree_s = np.array(tree_m), np.array(tree_s)
        grows = bool(tree_m[-1] >= 2 * tree_m[0] and np.all(np.diff(tree_m[2:]) > 0))
        ref_m, ref_s = pm[32768][0][:depth], pm[32768][1][:depth]
        diff = np.abs(tree_m - ref_m); tol = np.maximum(0.1 * tree_m, 2 * np.hypot(tree_s, ref_s))
        agrees = bool(np.all(diff < tol))
        print("growth on the exact lattice:", "yes" if grows else "no",
              f"(level {depth} / level 1 = {tree_m[-1] / tree_m[0]:.2f})")
        print("tree vs pool P=32768, within tolerance:", "yes" if agrees else "no", " |diff| =", diff, " tolerance =", tol)
        checks[w] = (grows, agrees)
    zdiff = np.abs(zeta_tree - zeta_pool[:len(zeta_tree)])[2:]
    ztol = 3 * np.hypot(zeta_tree_se, zeta_pool_se[:len(zeta_tree)])[2:]
    zeta_agrees = bool(np.all(zdiff < ztol))
    print("\nchaos exponent tree vs pool (transitions 3->4 and later), within tolerance:", "yes" if zeta_agrees else "no",
          " |diff| =", zdiff, " tolerance =", ztol)
    print("growth on the exact lattice in both windows:", "yes" if all(v[0] for v in checks.values()) else "no",
          "| pool within tolerance of the exact lattice (capacity and chaos exponent):", "yes" if zeta_agrees and all(v[1] for v in checks.values()) else "no")
    np.savez_compressed("../results/legendre_capacity_exact_vs_pool.npz", **out)
    print(f"total time {time.time() - t0:.0f} s")
