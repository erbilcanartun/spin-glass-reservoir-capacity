"""Capacity of the other bond distributions and lattices, compared with the step-resolved capacity formula.

Setting as in phase_capacity.py: input x uniform in [-1, 1] sets T = T0 (1 + eps x), eps = 0.1, T0 of each
model from models_statistics.py; features f_i = tanh K_i^(n)(T) of the pool; read-out noise s;
C = tr[S (S + s^2)^-1]; no input error.
Measured: pool P = 32768, grid of N = 1024 inputs, generations 1..depth (20 for b = 2, 13 for b = 3),
M = 64 and 256 from the first 1024 pool members, s = 0.05 .. 0.8, three seeds [62, model, P, seed].
Predicted (nothing fitted): hsg.CrossingSpectrum.capacity_steps(centre=False), fed with the density
of couplings at zero and the slopes there measured for the same model by models_statistics.py (other
pool, other seeds), and with a sign kernel:
    "ref"  the kernel of the reference model measured by crossing_statistics.py (generation 24), as a
           function of tau = (crossing rate) x (separation);
    "own"  the kernel measured for the model itself by models_statistics.py, generation max(n, n_k), n_k
           the first generation whose largest measured separation reaches tau = 4;
    "Poisson" the form exp(-2 tau), for comparison.

Domain of the formula: generations with s_n(T0) >= 10 and 1 <= Z <= N/20 (Z: sign changes per feature,
Kac-Rice, from models_statistics.py), measured C >= 10, M = 64 and 256, all s. Tolerance as in
capacity_second_pools.py and phase_capacity.py: every point within max(6 % of C_meas, 2 s.e., 0.5) and
r.m.s. relative deviation <= 4 %.
Printed comparisons, with their tolerances:
 consistency  ref against the stored values of capacity_second_pools.py (grid 8192, other seeds), on the
              points with Z <= N/20 and capacity >= 5 there: mean signed relative difference within
              1.5 % and at most 5 % of the points outside max(4 %, 3 combined s.e.).
 bonds        other bond distributions (pmJ, uni, lap): the formula with the "ref" kernel, per model.
 lattices     other lattices (d4, b3, b3pmJ, d26): the formula with the "own" kernel, per model.
 growth       every model except d2: the capacity at M = 256, s = 0.4 (mean of the seeds) increases at
              every step of the late generations (b = 2: n = 10..19; b = 3: n = 6..12) and the last
              value is at least 3 times the value at n = 12 (b = 2) or n = 8 (b = 3).
 control      d2, without a spin-glass phase. n_sink = first generation at which s_n < 1e-3 at the cold
              end of the window (models_statistics.py); the capacity at M = 256, s = 0.2 is <= 0.05 at
              every generation n >= n_sink + 2, in every seed.
 pool size    every model except ref and d2 again with P = 8192, two seeds: on the points with
              Z <= N/20 and capacity >= 10 at P = 32768, mean signed relative difference within 1.5 %
              and at most 5 % of the points outside max(4 %, 3 combined s.e.), over all models
              together; per model printed.
Also printed: the formula with the other kernels for every model; the formula for fewer than one sign
change; the capacity of d2 by generation.

Reads ../results/models_statistics.npz, crossing_statistics.npz and capacity_second_pools.npz; writes
../results/models_capacity.npz (measured and predicted capacities, domain, s_n, Z).
Run from code/ after models_statistics.py (about 7 minutes with 9 worker processes):
    python models_capacity.py | tee ../results/models_capacity_log.txt
"""
import time
from multiprocessing import Pool
import numpy as np
import hsg
import models_statistics as ms

N = 1024
P_MAIN, P_SMALL = (8192, 4096) if ms.DRY else (32768, 8192)
MS = (64, 256)
MMAX = 1024
S_VALUES = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
SEEDS = (0, 1) if ms.DRY else (0, 1, 2)
SEEDS_SMALL = (0, 1)
DMAX = ms.DMAX
WORKERS = 9
X = -1.0 + (2.0 * np.arange(N) + 1.0) / N
SECOND_POOLS = "../results/capacity_second_pools.npz"
REFK = "../results/crossing_statistics.npz"
VARIANTS = ("ref", "own", "Poisson")


def cap_task(args):
    im, Ppool, seed = args
    name, lat, dist, depth = ms.MODELS[im]
    T0 = float(np.load(f"{ms.OUT}/models_statistics.npz")["T0"][im])
    S = np.zeros((depth, MMAX, MMAX)); m1 = np.zeros((depth, MMAX)); cross = np.zeros((depth, MMAX))
    last = [None] * depth

    def visit(g, i, K):
        f = np.tanh(K[:, :MMAX])
        S[g - 1] += f.T @ f; m1[g - 1] += f.sum(axis=0)
        sg = np.signbit(K[:, :MMAX])
        if last[g - 1] is not None:
            cross[g - 1] += sg[0] != last[g - 1]
        cross[g - 1] += np.sum(sg[1:] != sg[:-1], axis=0)
        last[g - 1] = sg[-1].copy()

    batch = max(1, 8_000_000 // (Ppool * lat[0] * lat[1]))
    hsg.pool_columns_g([62 + ms.SEED_SHIFT, im, Ppool, seed], Ppool, depth, T0 * (1.0 + ms.EPS * X), visit, batch, lat, dist)
    caps = np.full((DMAX, len(MS), len(S_VALUES)), np.nan); zg = np.full(DMAX, np.nan)
    for g in range(depth):
        cov = S[g] / N - np.outer(m1[g] / N, m1[g] / N)
        for iM, M in enumerate(MS):
            c = np.zeros(len(S_VALUES))
            for j in range(MMAX // M):
                sl = slice(j * M, (j + 1) * M)
                ev = np.maximum(np.linalg.eigvalsh(cov[sl, sl]), 0.0)
                c += [np.sum(ev / (ev + s * s)) for s in S_VALUES]
            caps[g, iM] = c / (MMAX // M)
        zg[g] = cross[g].mean()
    return caps, zg


def kernel_generation(A, im):
    """Index of the first generation whose largest measured separation reaches tau = 4."""
    depth = int(A["depths"][im])
    ok = np.flatnonzero(A["nu0"][im, :depth] * A["deltas"][-1] >= 4.0)
    return int(ok[0]) if len(ok) else depth - 1


def predict_task(args):
    im, g = args
    A = np.load(f"{ms.OUT}/models_statistics.npz"); B = np.load(REFK)
    out = np.full((len(VARIANTS), len(MS), len(S_VALUES)), np.nan)
    if np.any(A["nnear"][im, :, g] < ms.NMIN) or A["Z"][im, g] > N / 5 or not np.all(A["pK0"][im, :, g] > 0):
        return out
    xg, wg, eps = A["xg"], A["wg"], ms.EPS
    pK0 = A["pK0"][im].mean(axis=0)[g]; quant = A["quant"][im, g]
    nodes = [(wg[m], 0.5, pK0[m], quant[m] * eps / (1.0 + eps * xg[m])) for m in range(7)]
    nu_ref = (B["pK0"] * B["absa"]).mean(axis=0)[:, 3]; flip_ref = B["flip"].mean(axis=0)
    gk = max(g, kernel_generation(A, im))
    kerns = ((nu_ref[23] * B["deltas"], 1.0 - 2.0 * flip_ref[23]), (A["nu0"][im, gk] * A["deltas"], 1.0 - 2.0 * A["flip"][im, gk]), None)
    for iv, kern in enumerate(kerns):
        sp = hsg.CrossingSpectrum(nodes, kernel=kern)
        for iM, M in enumerate(MS):
            for i_s, s in enumerate(S_VALUES):
                out[iv, iM, i_s] = sp.capacity_steps(M, s, centre=False)
    return out


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=2, suppress=True, linewidth=220)
    A = np.load(f"{ms.OUT}/models_statistics.npz")
    names = list(A["names"]); nm = len(names); depths = A["depths"]
    assert names == ms.NAMES
    small_models = [im for im, n in enumerate(names) if n not in ("ref", "d2")]
    tasks = [(im, P_MAIN, s) for im in range(nm) for s in SEEDS] + [(im, P_SMALL, s) for im in small_models for s in SEEDS_SMALL]
    ptasks = [(im, g) for im in range(nm) if names[im] != "d2" for g in range(int(depths[im]))]
    order = sorted(range(len(tasks)), key=lambda k: -tasks[k][1] * np.prod(ms.MODELS[tasks[k][0]][1]))
    with Pool(WORKERS) as mp:
        r_ = mp.map(cap_task, [tasks[k] for k in order], chunksize=1)
        res = dict(zip([tasks[k] for k in order], r_))
        print(f"capacities done [{time.time() - t0:.0f} s]", flush=True)
        pres = dict(zip(ptasks, mp.map(predict_task, ptasks, chunksize=2)))
    print(f"predictions done [{time.time() - t0:.0f} s]", flush=True)
    raw = np.array([[res[im, P_MAIN, s][0] for s in SEEDS] for im in range(nm)])            # (model, seed, gen, M, s)
    zgrid = np.array([[res[im, P_MAIN, s][1] for s in SEEDS] for im in range(nm)]).mean(axis=1)
    meas = raw.mean(axis=1); se = raw.std(axis=1, ddof=1) / np.sqrt(len(SEEDS))
    pred = np.full((len(VARIANTS), nm, DMAX, len(MS), len(S_VALUES)), np.nan)
    for (im, g), o in pres.items():
        pred[:, im, g] = o
    s_n = A["s"].mean(axis=1)[:, :, 3]; Z = A["Z"]
    checks = {}
    print(f"pool {P_MAIN}, grid {N}, seeds {SEEDS}")
    print("\nper model: T0 | capacity at M = 256, s = 0.2 by generation (mean of the seeds)")
    for im, n in enumerate(names):
        print(f"  {n:6s} T0 = {A['T0'][im]:.3f} | " + " ".join(f"{v:6.1f}" for v in meas[im, :int(depths[im]), 1, 2]))
    print("per model: sign changes per feature, Kac-Rice (models_statistics.py) / counted on the grid here")
    for im, n in enumerate(names):
        print(f"  {n:6s} | " + " ".join(f"{a:.3g}/{b:.3g}" for a, b in zip(Z[im, :int(depths[im])], zgrid[im, :int(depths[im])])))

    # ---- consistency with capacity_second_pools.npz
    R = np.load(SECOND_POOLS)
    old, old_se = R["meas_T0.3"][1, :DMAX, :2], R["se_T0.3"][1, :DMAX, :2]
    dom0 = (R["Z_T0.3"][1, :DMAX] <= N / 20)[:, None, None] & (old >= 5.0)
    rel0 = (meas[0] - old) / old
    out0 = np.abs(meas[0] - old) > np.maximum(0.04 * old, 3.0 * np.sqrt(se[0] ** 2 + old_se ** 2))
    checks["consistency"] = bool(abs(rel0[dom0].mean()) <= 0.015 and out0[dom0].mean() <= 0.05)
    print(f"\nconsistency, ref against capacity_second_pools: {int(dom0.sum())} points; mean signed relative difference {rel0[dom0].mean():+.4f}, r.m.s. {np.sqrt(np.mean(rel0[dom0] ** 2)):.4f},"
          f" largest {np.max(np.abs(rel0[dom0])):.4f}, fraction outside {out0[dom0].mean():.4f}; within tolerance:", "yes" if checks["consistency"] else "no")

    # ---- the formula in its domain: other bond distributions and other lattices
    base = (Z <= N / 20)[:, :, None, None] & (meas >= 10.0) & (s_n >= 10.0)[:, :, None, None]
    dom = base & (Z >= 1.0)[:, :, None, None]
    tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5)
    within = np.zeros((len(VARIANTS), nm), dtype=bool)
    print("\nformula in its domain (s_n >= 10, 1 <= Z <= N/20, C >= 10): per model and kernel: points, outside tolerance, r.m.s., mean signed, largest relative deviation")
    for im, n in enumerate(names):
        if n == "d2":
            continue
        gens = np.flatnonzero(np.any(dom[im], axis=(1, 2))) + 1
        print(f"  {n:6s} generations {gens.min() if len(gens) else '-'}..{gens.max() if len(gens) else '-'}, kernel generation of 'own': {kernel_generation(A, im) + 1}")
        for iv, v in enumerate(VARIANTS):
            d = dom[im] & np.isfinite(pred[iv, im])
            dev = meas[im] - pred[iv, im]; rel = dev / meas[im]
            nb = int((np.abs(dev)[d] > tol[im][d]).sum()); rms = float(np.sqrt(np.mean(rel[d] ** 2))) if d.any() else np.nan
            within[iv, im] = bool(d.any() and nb == 0 and rms <= 0.04 and d.sum() == dom[im].sum())
            print(f"      {v:8s} {int(d.sum()):4d} {nb:3d} {rms:.4f} {np.mean(rel[d]) if d.any() else np.nan:+.4f} {np.max(np.abs(rel[d])) if d.any() else np.nan:.4f}  {'within' if within[iv, im] else 'outside'}")
            if (v == "ref" and n in ms.SAME_LATTICE) or (v == "own" and n not in ms.SAME_LATTICE and n != "ref"):
                for g, iM, i_s in np.argwhere(d & (np.abs(dev) > tol[im]))[:20]:
                    print(f"         outside: n {g + 1}, M {MS[iM]}, s {S_VALUES[i_s]}: measured {meas[im, g, iM, i_s]:.2f} ± {se[im, g, iM, i_s]:.2f}, predicted {pred[iv, im, g, iM, i_s]:.2f} (s_n {s_n[im, g]:.1f}, Z {Z[im, g]:.2f})")
    same_lat = [names.index(n) for n in ms.SAME_LATTICE]; other_lat = [im for im, n in enumerate(names) if n not in ms.SAME_LATTICE and n not in ("ref", "d2")]
    checks["bonds"] = bool(all(within[0, im] for im in same_lat)); checks["lattices"] = bool(all(within[1, im] for im in other_lat))
    print("pmJ, uni, lap with the reference kernel, within tolerance:", "yes" if checks["bonds"] else "no", "|", ", ".join(names[im] for im in other_lat), "with their own kernel, within tolerance:", "yes" if checks["lattices"] else "no")
    print("the formula for fewer than one sign change (otherwise the same domain), own kernel: points, mean signed, r.m.s., largest, outside")
    for im, n in enumerate(names):
        if n == "d2":
            continue
        d = base[im] & (Z[im] < 1.0)[:, None, None] & np.isfinite(pred[1, im])
        if d.any():
            rel = (meas[im] - pred[1, im]) / meas[im]
            print(f"  {n:6s} {int(d.sum()):4d} {rel[d].mean():+.4f} {np.sqrt(np.mean(rel[d] ** 2)):.4f} {np.max(np.abs(rel[d])):.4f} {int((np.abs(meas[im] - pred[1, im])[d] > tol[im][d]).sum())}")

    # ---- growth of the capacity in the late generations
    bad = []
    for im, (n, lat, dist, depth) in enumerate(ms.MODELS):
        if n == "d2":
            continue
        c = meas[im, :depth, 1, 3]
        lo, mid = (9, 11) if lat[0] == 2 else (5, 7)
        a_ok = bool(np.all(np.diff(c[lo:depth]) > 0)); b_ok = bool(c[depth - 1] >= 3.0 * c[mid])
        print(f"  growth {n:6s}: increasing {a_ok}; last / reference generation {c[depth - 1] / c[mid]:.2f}; last value {c[depth - 1]:.1f}")
        if not (a_ok and b_ok):
            bad.append(n)
    checks["growth"] = len(bad) == 0
    print("growth in every model:", "yes" if checks["growth"] else f"no, not in {bad}")

    # ---- control without a spin-glass phase (d2)
    i2 = names.index("d2")
    cold = A["s_ends"][i2, :, :, 1].mean(axis=0)
    below = np.flatnonzero(cold < 1e-3)
    n_sink = int(below[0]) + 1 if len(below) else 10 ** 6
    c2 = raw[i2, :, :, 1, 2]                                                               # (seed, gen)
    if n_sink + 2 <= DMAX:
        w = float(np.nanmax(c2[:, n_sink + 1:])); checks["control"] = bool(w <= 0.05)
        print(f"control d2: n_sink = {n_sink}; largest capacity (M = 256, s = 0.2) from generation {n_sink + 2}: {w:.2e}; at most 0.05:", "yes" if checks["control"] else "no")
    else:
        checks["control"] = False
        print(f"control d2: n_sink = {n_sink}: no generation n >= n_sink + 2 in the run")
    print("   d2: capacity by generation at M = 256, s = 0.05:", meas[i2, :, 1, 0], " s = 0.2:", meas[i2, :, 1, 2], " s_n at T0:", s_n[i2])

    # ---- pool size
    d_all, o_all = [], []
    for im in small_models:
        sm = np.array([res[im, P_SMALL, s][0] for s in SEEDS_SMALL])
        small = sm.mean(axis=0); small_se = sm.std(axis=0, ddof=1) / np.sqrt(len(SEEDS_SMALL))
        dom_p = (Z[im] <= N / 20)[:, None, None] & (meas[im] >= 10.0)
        rel = (small - meas[im]) / meas[im]
        out = np.abs(small - meas[im]) > np.maximum(0.04 * meas[im], 3.0 * np.sqrt(small_se ** 2 + se[im] ** 2))
        d_all.append(rel[dom_p]); o_all.append(out[dom_p])
        print(f"  pool size {names[im]:6s}: {int(dom_p.sum()):4d} points, mean signed {rel[dom_p].mean():+.4f}, r.m.s. {np.sqrt(np.mean(rel[dom_p] ** 2)):.4f}, largest {np.max(np.abs(rel[dom_p])):.4f}, outside {int(out[dom_p].sum())}")
    d_ = np.concatenate(d_all); o_ = np.concatenate(o_all)
    checks["pool size"] = bool(abs(d_.mean()) <= 0.015 and o_.mean() <= 0.05)
    print(f"pool {P_SMALL} against {P_MAIN}: {d_.size} points, mean signed {d_.mean():+.4f}, fraction outside {o_.mean():.4f}; within tolerance:", "yes" if checks["pool size"] else "no")

    print("\nwithin tolerance:", " | ".join(f"{k}: {'yes' if v else 'no'}" for k, v in checks.items()))
    np.savez_compressed(f"{ms.OUT}/models_capacity.npz", names=np.array(names), Ms=np.array(MS), s_values=S_VALUES, N=N, meas=meas, se=se, raw=raw,
                        zgrid=zgrid, pred_ref=pred[0], pred_own=pred[1], pred_poisson=pred[2], domain=dom, s_n=s_n, Z=Z)
    print(f"total time {time.time() - t0:.0f} s")
