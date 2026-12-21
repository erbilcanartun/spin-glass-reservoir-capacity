"""Capacity from pools of 2^18 couplings against pools of 32768 at T0 = 0.5, generations 1..24.

Pools of P = 2^18 couplings are compared with the six pools of P = 32768 used for the comparison of
total capacity (capacity_comparison.py seeds 0..2 and calibration_replicas.py seeds 3..5), with the
same protocol as pool_size_T03.py at T0 = 0.3: generations 1..24, eps = 0.1 and 0.3, M = 64, 256,
1024 from the first 1024 pool members in disjoint blocks, s = 0.05, 0.1, 0.2, 0.4, 0.8, grid
N = 8192, C = tr[G (G + s^2)^-1]. Four pools per window, seeds [92, 1, eps index, P, 0..3].

Domain D: generations with Kbar_n >= 10 and 1 <= Z <= N/20 (Z from the calibrated rate) and mean
capacity of the P = 32768 pools at least 10; eps = 0.1, 0.3; all M and s. Printed, each with its
limit, with d = (C_big - C_small) / C_small:
 pool size on D: |mean d| <= 1.5 % and at most 5 % of the settings with
     |C_big - C_small| > max(4 % of C_small, 3 combined standard errors).
 depth, D with n >= 16: |mean d| <= 1.5 % and r.m.s. d <= 3 %.
 crossing prediction against the large pools on D: every setting inside the band
     max(6 % of C_big, 2 s.e., 0.5) and r.m.s. relative deviation <= 4 %.
 size of the shift on D: r.m.s. d <= 0.5 %, the level below which the pool-size shift is small
     compared with the r.m.s. discrepancy of the prediction at this temperature.
Also printed: d below 80 % of the feature ceiling, and d by generation and by M.

Writes ../results/pool_size_T05.npz. Needs capacity_comparison.npz and calibration_replicas.npz in
../results. Run from this folder (about 2.5 h with 4 worker processes; 16 GB of memory):
    python pool_size_T05.py | tee ../results/pool_size_T05_log.txt
To resume a run, pass `--checkpoints <folder>` on both invocations. Use a dedicated folder
for the same simulation parameters and code version.
`python pool_size_T05.py dry <folder>` runs a reduced configuration (P = 4096, N = 256, depth 12,
seeds [992, ...]) for testing the code and writes to <folder>.
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import hsg

DEPTH, N0, P, T0 = 24, 8192, 1 << 18, 0.5
EPS_ALL = (0.03, 0.1, 0.3)
IE = (1, 2)
MS = (64, 256, 1024)
MMAX = 1024
S_VALUES = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
SEEDS = (0, 1, 2, 3)
BATCH = 4
WORKERS = 4
REF = "../results/capacity_comparison.npz"
REF_EXTRA = "../results/calibration_replicas.npz"
DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"
LABEL, OUT = (992, sys.argv[2]) if DRY else (92, "../results")
if DRY:
    DEPTH, N0, P, SEEDS = 12, 256, 4096, (0, 1)


def cap_task(args):
    ie, seed = args
    eps = EPS_ALL[ie]
    x = -1.0 + (2.0 * np.arange(N0) + 1.0) / N0
    T = T0 * (1.0 + eps * x)
    sd = [LABEL, 1, ie, P, seed]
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
    checkpoint = None
    if len(sys.argv) == 3 and sys.argv[1] == "--checkpoints":
        checkpoint = Path(sys.argv[2])
        checkpoint.mkdir(parents=True, exist_ok=True)
    elif len(sys.argv) != 1 and not (DRY and len(sys.argv) == 3):
        sys.exit("Usage: pool_size_T05.py [dry <folder> | --checkpoints <folder>]")

    res = {}
    paths = {}
    if checkpoint is not None:
        for ie, seed in tasks:
            path = checkpoint / f"window-{ie}-seed-{seed}.npz"
            paths[ie, seed] = path
            if path.exists():
                with np.load(path) as saved:
                    res[ie, seed] = (saved["caps"], saved["crossings"])
                print(f"Loaded window {ie}, seed {seed}", flush=True)

    pending = [task for task in tasks if task not in res]
    if pending:
        with Pool(min(WORKERS, len(pending))) as mp:
            for task, result in zip(pending, mp.imap(cap_task, pending, chunksize=1)):
                res[task] = result
                if checkpoint is not None:
                    path = paths[task]
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp, caps=result[0], crossings=result[1])
                    tmp.replace(path)
                print(f"Finished window {task[0]}, seed {task[1]} [{time.time() - t0:.0f} s]", flush=True)
    print(f"{len(tasks)} pools of P = {P} done [{time.time() - t0:.0f} s]", flush=True)

    big = np.array([[res[ie, s][0] for s in SEEDS] for ie in IE])           # (eps, seed, n, M, s)
    zbig = np.array([[res[ie, s][1] for s in SEEDS] for ie in IE]).mean(axis=1)
    out = dict(caps_big=big, zgrid_big=zbig, eps=np.array([EPS_ALL[i] for i in IE]), Ms=np.array(MS),
               s_values=S_VALUES, N=N0, P=P, seeds=np.array(SEEDS))
    if DRY:
        print("reduced configuration: capacities (mean over pools), eps = 0.1, M = 256:")
        print(big[0].mean(axis=0)[:, 1])
        np.savez_compressed(OUT + "/pool_size_T05.npz", **out)
        sys.exit(0)

    A = np.load(REF)
    small = np.concatenate([A["caps_seed_T0.5"], np.load(REF_EXTRA)["extra_caps"]], axis=0)   # (seed, eps, n, M, s)
    assert small.shape[0] == 6
    small = small[:, list(IE)].transpose(1, 0, 2, 3, 4)                     # (eps, seed, n, M, s)
    printed = A["printed_T0.5"][list(IE)]; Z = A["Z_T0.5"][list(IE)]; Kbar = A["Kbar_T0.5"]
    zsmall = A["zgrid_T0.5"][list(IE)]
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
    m1_, f1_, r1_ = float(d[D].mean()), float(outside[D].mean()), float(np.sqrt(np.mean(d[D] ** 2)))
    within["pool size"] = abs(m1_) <= 0.015 and f1_ <= 0.05
    print(f"\npool size on D: {nD} settings; mean d {m1_:+.4f}; r.m.s. d {r1_:.4f}; largest |d|"
          f" {np.abs(d[D]).max():.4f}; outside max(4 %, 3 combined s.e.): {int(outside[D].sum())} ({f1_:.3f})"
          f" -> {'within the limits' if within['pool size'] else 'outside the limits'}")
    m2_, r2_ = float(d[deep].mean()), float(np.sqrt(np.mean(d[deep] ** 2)))
    within["depth"] = abs(m2_) <= 0.015 and r2_ <= 0.03
    print(f"depth, n >= 16 on D: {int(deep.sum())} settings; mean d {m2_:+.4f}; r.m.s. d {r2_:.4f}; largest |d|"
          f" {np.abs(d[deep]).max():.4f} -> {'within the limits' if within['depth'] else 'outside the limits'}")
    dev = mb - printed; tol = np.maximum(np.maximum(0.06 * mb, 2 * sb), 0.5); rel = dev / mb
    nbad = int((np.abs(dev)[D] > tol[D]).sum()); rms3 = float(np.sqrt(np.mean(rel[D] ** 2)))
    within["prediction"] = nbad == 0 and rms3 <= 0.04
    print(f"crossing prediction against P = {P} on D: {nD} settings; outside the band {nbad}; r.m.s. {rms3:.4f};"
          f" mean signed {rel[D].mean():+.4f}; largest {np.abs(rel[D]).max():.4f} -> {'within the limits' if within['prediction'] else 'outside the limits'}")
    rel_s = (ms - printed) / ms
    print(f"   for comparison, crossing prediction against P = 32768 on D: r.m.s. {np.sqrt(np.mean(rel_s[D] ** 2)):.4f};"
          f" mean signed {rel_s[D].mean():+.4f}")
    within["size of the shift"] = r1_ <= 0.005
    print(f"size of the shift, r.m.s. d on D at most 0.5 %: {r1_:.4f} -> {'within the limit' if within['size of the shift'] else 'outside the limit'}")
    low = D & (printed <= 0.8 * (np.array(MS)[:, None] / (1.0 + S_VALUES[None, :] ** 2))[None, None])
    print(f"   below 80 % of the ceiling: {int(low.sum())} settings; mean d {d[low].mean():+.4f};"
          f" r.m.s. d {np.sqrt(np.mean(d[low] ** 2)):.4f}; largest |d| {np.abs(d[low]).max():.4f}")

    print("\nmean relative difference d (P = 2^18 minus 32768) by generation, over M and s with C_small >= 10;"
          " '*' outside D")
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
    np.savez_compressed(OUT + "/pool_size_T05.npz", **out)
    print(f"total time {time.time() - t0:.0f} s")
