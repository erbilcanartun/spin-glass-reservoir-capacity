"""Explained fraction of single tones on a second set of pools, with the domain split at five sign changes.

The measurement of fourier_targets.py repeated on new pools, seeds [55, window, pool, seed] with seed
0, 1, 2; everything else (T0 = 0.3, eps = 0.1 and 0.3, pool 32768, grid 8192 + 2 x 1024, generations
7..23, M = 64, 256, 1024, s = 0.05, 0.2, 0.8, r = 0, 0.01, 0.03, 18 wave numbers) as there. The
predictions do not depend on a seed and are read from ../results/fourier_targets.npz together with Z
and the wave-number domain 8 <= k <= pi N / 16. Generations with 1 <= Z < 5 sign changes per feature
and with 5 <= Z <= N/20 are reported separately. Printed:
 - no input error and input error r = 0.01, 0.03, 5 <= Z <= N/20: points outside the band
   |mean over seeds of (measured - predicted)| <= max(0.03, 3 s.e.), r.m.s. difference (band 0.015),
   mean signed and largest difference;
 - 1 <= Z < 5, all three r: largest |difference| (band 0.06), mean signed difference (band 0.01),
   r.m.s. and points outside max(0.03, 3 s.e.);
 - the largest measured fraction minus the ceiling of the target, and the seed scatter.

Run from code/ (after fourier_targets.py; about 11 minutes with six worker processes):
    python fourier_targets_second_pools.py    summary to standard output, saved as ../results/fourier_targets_second_pools_log.txt
Output: ../results/fourier_targets_second_pools.npz (meas, se: (eps, generation, r, M, s, k)).
"""
import time
from multiprocessing import Pool
import numpy as np
import fourier_targets as ft

ft.BASE = 55                                 # second set of pools (set on import, so also in the worker processes)

if __name__ == "__main__":
    t0 = time.time()
    tasks = [(ie, s) for ie in range(len(ft.EPS)) for s in ft.SEEDS]
    with Pool(ft.WORKERS) as mp:
        res = dict(zip(tasks, mp.imap(ft.cap_task, tasks, chunksize=1)))
    print(f"seeds [55, ..]: features and explained fractions done [{time.time() - t0:.0f} s]", flush=True)
    R = np.load("../results/fourier_targets.npz")
    pred, Z, kdom = R["pred"], R["Z"], R["kdom"]
    raw = np.array([[res[ie, s][0] for s in ft.SEEDS] for ie in range(len(ft.EPS))])
    meas = raw.mean(axis=1); se = raw.std(axis=1, ddof=1) / np.sqrt(len(ft.SEEDS))
    d = meas - pred
    tol = np.maximum(0.03, 3.0 * se)
    base = kdom[None, None, None, None, None, :] & np.ones(d.shape, dtype=bool)
    hi = base & ((Z >= 5.0) & (Z <= ft.N / 20))[:, :, None, None, None, None]
    lo = base & ((Z >= 1.0) & (Z < 5.0))[:, :, None, None, None, None]
    agrees = {}
    for key, rsel, what in (("no input error, Z >= 5", [0], "no input error"), ("input error, Z >= 5", [1, 2], "input error r = 0.01, 0.03")):
        dm = hi[:, :, rsel]; dd = d[:, :, rsel]
        nbad = int((np.abs(dd)[dm] > tol[:, :, rsel][dm]).sum()); rms = float(np.sqrt(np.mean(dd[dm] ** 2)))
        agrees[key] = nbad == 0 and rms <= 0.015
        print(f"single targets, {what}, Z >= 5: {int(dm.sum())} points; outside max(0.03, 3 s.e.): {nbad}; r.m.s. difference {rms:.4f};"
              f" mean signed {dd[dm].mean():+.4f}; largest |difference| {np.abs(dd[dm]).max():.4f} ->", "all inside the band, r.m.s. <= 0.015" if agrees[key] else "not all inside the band or r.m.s. > 0.015")
    big, ms = float(np.abs(d[lo]).max()), float(d[lo].mean())
    agrees["1 <= Z < 5"] = big <= 0.06 and abs(ms) <= 0.01
    print(f"single targets, 1 <= Z < 5, all r: {int(lo.sum())} points; largest |difference| {big:.4f}; mean signed {ms:+.4f};"
          f" r.m.s. {np.sqrt(np.mean(d[lo] ** 2)):.4f}; outside max(0.03, 3 s.e.): {int((np.abs(d)[lo] > tol[lo]).sum())} ->", "|difference| <= 0.06 and |mean signed| <= 0.01" if agrees["1 <= Z < 5"] else "|difference| > 0.06 or |mean signed| > 0.01")
    over = raw[:, :, :, 1:] - R["ceiling"][None, None, None, :, None, None, :]
    print(f"largest measured fraction minus ceiling {over.max():+.2e}; seed scatter (s.e.) median {np.median(se[hi]):.4f}, largest {se[hi].max():.4f}")
    print("inside the bands:", " | ".join(f"{k}: {'yes' if v else 'no'}" for k, v in agrees.items()))
    np.savez_compressed("../results/fourier_targets_second_pools.npz", meas=meas, se=se)
    print(f"total time {time.time() - t0:.0f} s")
