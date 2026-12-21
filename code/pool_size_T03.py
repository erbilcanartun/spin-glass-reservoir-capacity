"""Capacity from pools of 2^18 couplings against pools of 32768 at T0 = 0.3, generations 1..24.

Since 32768 = 8^5, the ancestry of one pool member covers the whole pool five generations back, so
the M features of a pool of P = 32768 are not independent blocks. This script measures the capacity
on pools eight times larger and compares it with the stored capacities of the six pools of
P = 32768 of capacity_comparison.py, and the crossing prediction with the larger pools.

Measurement as in capacity_comparison.py (T0 = 0.3): generations 1..24, eps = 0.1 and 0.3, M = 64,
256, 1024 from the first 1024 pool members (disjoint blocks; mean over the blocks of a pool),
s = 0.05, 0.1, 0.2, 0.4, 0.8, grid N = 8192, C = tr[G (G + s^2)^-1]. Pool P = 2^18 = 262144, four
pools, seeds [92, 0, eps index, P, 0..3], wiring hsg.wiring (stored once as int32). Reference: the
six pools [91, 0, eps index, 32768, 0..5] of capacity_comparison.py (../results/capacity_comparison.npz,
caps_seed_T0.3). Prediction: the crossing prediction stored in the same file (printed_T0.3;
statistics of crossing_statistics.py).

Domain D: generations with Kbar_n >= 10 and 1 <= Z <= N/20 (Z from the rate), and capacity of the
P = 32768 pools at least 10; eps = 0.1, 0.3; all M and s. Printed, each with its limit:
 pool size: relative difference d = (C_big - C_small) / C_small on D; limits: mean of d within
    +-1.5 %, and at most 5 % of the settings with |C_big - C_small| > max(4 % of C_small, 3 combined
    s.e.), combined s.e. = sqrt(se_big^2 + se_small^2), s.e. over pools.
 depth: the settings of D with n >= 16; limits: mean of d within +-1.5 % and r.m.s. of d at most 3 %
    (a bias that grows with depth could average out over all of D).
 prediction against the large pools on D: band max(6 %, 2 s.e., 0.5); limits: every setting inside
    the band and r.m.s. relative deviation at most 4 %.
Also printed: d by generation and by M, including n = 21..24 outside D (Z > N/20, the grid does not
resolve the sign changes), and the sign changes counted on the grid in both pool sizes.

Writes ../results/pool_size_T03.npz. Needs ../results/capacity_comparison.npz. Run from this folder
(about 8 h with 4 worker processes; 16 GB of memory):
    python pool_size_T03.py | tee ../results/pool_size_T03_log.txt
`python pool_size_T03.py dry <folder>` runs a reduced configuration (seeds [992, ...], P = 4096,
N = 256, depth 12) for testing the code and writes to <folder>.
"""
import sys
import time
from multiprocessing import Pool
import numpy as np
import hsg

DEPTH, N0, P, T0 = 24, 8192, 1 << 18, 0.3
EPS_ALL = (0.03, 0.1, 0.3)
IE = (1, 2)                                     # eps = 0.1, 0.3
MS = (64, 256, 1024)
MMAX = 1024
S_VALUES = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
SEEDS = (0, 1, 2, 3)
BATCH = 4                                       # temperatures per batch (execution only; results do not depend on it)
WORKERS = 4                                     # 8 workers exceed 16 GB of memory
REF = "../results/capacity_comparison.npz"
DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
LABEL, OUT = (992, sys.argv[2]) if DRY else (92, "../results")
if DRY:
    DEPTH, N0, P, SEEDS = 12, 256, 4096, (0, 1)


def cap_task(args):
    ie, seed = args
    eps = EPS_ALL[ie]
    x = -1.0 + (2.0 * np.arange(N0) + 1.0) / N0
    T = T0 * (1.0 + eps * x)
    sd = [LABEL, 0, ie, P, seed]
    J = np.random.default_rng([*sd, 1]).standard_normal(P)
    wires = [hsg.wiring(sd, g, P).astype(np.int32) for g in range(DEPTH)]
    S = np.zeros((DEPTH, MMAX, MMAX)); m1 = np.zeros((DEPTH, MMAX)); cross = np.zeros((DEPTH, MMAX))
    last = [None] * DEPTH
    for i in range(0, N0, BATCH):
        K = J[None, :] / T[i:i + BATCH, None]
        for g in range(DEPTH):
            K = hsg.combine(K[:, wires[g]])
            f = np.tanh(K[:, :MMAX])
            S[g] += f.T @ f; m1[g] += f.sum(axis=0)
            sg = np.signbit(K[:, :MMAX])
            if last[g] is not None:
                cross[g] += sg[0] != last[g]
            cross[g] += np.sum(sg[1:] != sg[:-1], axis=0)
            last[g] = sg[-1].copy()
    caps = np.zeros((DEPTH, len(MS), len(S_VALUES)))
    for g in range(DEPTH):
        cov = S[g] / N0 - np.outer(m1[g] / N0, m1[g] / N0)
        for iM, M in enumerate(MS):
            c = np.zeros(len(S_VALUES))
            for j in range(MMAX // M):
                ev = np.maximum(np.linalg.eigvalsh(cov[j * M:(j + 1) * M, j * M:(j + 1) * M]), 0.0)
                c += [np.sum(ev / (ev + s * s)) for s in S_VALUES]
            caps[g, iM] = c / (MMAX // M)
    return caps, cross.mean(axis=1)


def mean_se(a):
    a = np.asarray(a, dtype=float)
    return a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    tasks = [(ie, s) for ie in IE for s in SEEDS]
    with Pool(min(WORKERS, len(tasks))) as mp:
        res = dict(zip(tasks, mp.imap(cap_task, tasks, chunksize=1)))
    print(f"{len(tasks)} pools of P = {P} done [{time.time() - t0:.0f} s]", flush=True)

    big = np.array([[res[ie, s][0] for s in SEEDS] for ie in IE])           # (eps, seed, n, M, s)
    zbig = np.array([[res[ie, s][1] for s in SEEDS] for ie in IE]).mean(axis=1)
    out = dict(caps_big=big, zgrid_big=zbig, eps=np.array([EPS_ALL[i] for i in IE]), Ms=np.array(MS),
               s_values=S_VALUES, N=N0, P=P, seeds=np.array(SEEDS))
    if DRY:
        print("reduced configuration: capacities (mean over pools), eps = 0.1, M = 256:")
        print(big[0].mean(axis=0)[:, 1])
        np.savez_compressed(OUT + "/pool_size_T03.npz", **out)
        sys.exit(0)

    A = np.load(REF)
    small = A["caps_seed_T0.3"][:, list(IE)].transpose(1, 0, 2, 3, 4)       # (eps, seed, n, M, s)
    printed = A["printed_T0.3"][list(IE)]; Z = A["Z_T0.3"][list(IE)]; Kbar = A["Kbar_T0.3"]
    zsmall = A["zgrid_T0.3"][list(IE)]
    mb, sb = mean_se(big.transpose(1, 0, 2, 3, 4)); ms, ss = mean_se(small.transpose(1, 0, 2, 3, 4))
    gen = (Kbar >= 10.0)[None, :] & (Z >= 1.0) & (Z <= N0 / 20)                # (eps, n)
    D = gen[:, :, None, None] & (ms >= 10.0)
    d = (mb - ms) / ms
    cse = np.sqrt(sb ** 2 + ss ** 2)
    outside = np.abs(mb - ms) > np.maximum(0.04 * ms, 3 * cse)
    nD = int(D.sum())
    gidx = np.arange(1, DEPTH + 1)[None, :, None, None] * np.ones_like(D, dtype=int)
    deep = D & (gidx >= 16)

    within = {}
    m1_, f1_ = float(d[D].mean()), float(outside[D].mean())
    within["pool size"] = abs(m1_) <= 0.015 and f1_ <= 0.05
    print(f"\npool size on D: {nD} settings; mean d {m1_:+.4f}; r.m.s. d {np.sqrt(np.mean(d[D] ** 2)):.4f}; largest |d|"
          f" {np.abs(d[D]).max():.4f}; outside max(4 %, 3 combined s.e.): {int(outside[D].sum())} ({f1_:.3f})"
          f" -> {'within the limits' if within['pool size'] else 'outside the limits'}")
    m2_, r2_ = float(d[deep].mean()), float(np.sqrt(np.mean(d[deep] ** 2)))
    within["depth"] = abs(m2_) <= 0.015 and r2_ <= 0.03
    print(f"depth, n >= 16 on D: {int(deep.sum())} settings; mean d {m2_:+.4f}; r.m.s. d {r2_:.4f}; largest |d|"
          f" {np.abs(d[deep]).max():.4f} -> {'within the limits' if within['depth'] else 'outside the limits'}")
    dev = mb - printed; tol = np.maximum(np.maximum(0.06 * mb, 2 * sb), 0.5); rel = dev / mb
    nbad = int((np.abs(dev)[D] > tol[D]).sum()); rms3 = float(np.sqrt(np.mean(rel[D] ** 2)))
    within["prediction"] = nbad == 0 and rms3 <= 0.04
    print(f"crossing prediction against P = {P} on D: {nD} settings; outside the band {nbad}; r.m.s. {rms3:.4f}; mean signed"
          f" {rel[D].mean():+.4f}; largest {np.abs(rel[D]).max():.4f} -> {'within the limits' if within['prediction'] else 'outside the limits'}")
    rel_s = (ms - printed) / ms
    print(f"   for comparison, crossing prediction against P = 32768 on D: r.m.s. {np.sqrt(np.mean(rel_s[D] ** 2)):.4f};"
          f" mean signed {rel_s[D].mean():+.4f}")

    print("\nmean relative difference d (P = 2^18 minus 32768) by generation,"
          " over M and s with C_small >= 10; '*' outside D")
    for k, ie in enumerate(IE):
        print(f"  eps = {EPS_ALL[ie]}")
        for g in range(DEPTH):
            sel = ms[k, g] >= 10.0
            if not sel.any():
                continue
            flag = " " if gen[k, g] else "*"
            byM = [f"{d[k, g, iM][sel[iM]].mean():+.4f}" if sel[iM].any() else "   --  " for iM in range(len(MS))]
            print(f"   n {g + 1:2d}{flag} Z {Z[k, g]:8.2f} counted {zsmall[k, g]:8.2f} / {zbig[k, g]:8.2f}  d over all {d[k, g][sel].mean():+.4f}"
                  f"  by M {' '.join(byM)};  M=1024: C {ms[k, g, 2, 0]:7.1f} / {mb[k, g, 2, 0]:7.1f} (s=0.05),"
                  f" {ms[k, g, 2, 2]:7.1f} / {mb[k, g, 2, 2]:7.1f} (s=0.2), {ms[k, g, 2, 4]:6.1f} / {mb[k, g, 2, 4]:6.1f} (s=0.8)")
    print("\nsummary:", " | ".join(f"{k}: {'within' if v else 'outside'}" for k, v in within.items()))
    out.update(caps_small=small, D=D, d=d, printed=printed)
    np.savez_compressed(OUT + "/pool_size_T03.npz", **out)
    print(f"total time {time.time() - t0:.0f} s")
