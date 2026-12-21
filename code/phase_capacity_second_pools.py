"""Capacity over the spin-glass phase on two further pools, against the crossing prediction.

In phase_capacity.py the settings outside the band of agreement of the crossing prediction lie where a
feature has fewer than one sign change in the window (Z < 1); there the two seeds differ by more than
the standard error from two seeds suggests. For Z < 1 the deviation can be noise of the measurement
(few sign changes in the measured sample) or a bias of the formula. This script compares the
prediction for Z >= 1 on two further pools and measures the bias for Z < 1 with four pools.

Measured exactly as in phase_capacity.py (pool 32768, grid 1024, generations 1..20, M = 64 and 256,
same s), at all points labelled SG of the main grid, with two further seeds [42, point index, 32768,
seed], seed = 2, 3. Predictions are the stored ones of phase_capacity.py (zero statistics of
phase_crossing_statistics.py, sign kernel of crossing_statistics.py); nothing is recomputed or fitted.

Comparisons:
 (1) Z >= 1. Domain as in phase_capacity.py (points labelled SG, s_n(T0) >= 10, Z <= N/20, measured
     C >= 10, all M and s) and in addition Z >= 1 (Kac-Rice, from phase_crossing_statistics.py).
     Measured value: mean of the two further seeds. Band of agreement: |C_meas - C_pred| <= max(6 % of
     C_meas, 2 s.e., 0.5) at every setting, and an r.m.s. relative deviation of at most 4 %.
 (2) Bias for fewer than one sign change (Z < 1, otherwise the same domain; all four seeds, the two
     of phase_capacity.py and the two further ones): the mean signed relative deviation over these
     settings, against +-2 %. (Single settings are not compared: the measurement noise there is of
     the size of the band.)
Also printed: the deviation for Z < 1 by number of sign changes in the measured sample, with the
scatter between seeds. Arrays: ../results/phase_capacity_second_pools.npz.

Run from code/ after phase_capacity.py (about 17 minutes with ten worker processes):
    python phase_capacity_second_pools.py | tee ../results/phase_capacity_second_pools_log.txt
"""
import time
from multiprocessing import Pool
import numpy as np
import phase_capacity as capacity

NEW_SEEDS = (2, 3)
WORKERS = 10

if __name__ == "__main__":
    t0 = time.time()
    R = np.load("../results/phase_capacity.npz")
    pts = [(float(a), float(b)) for a, b in R["points"]]
    n_main = int(R["n_main"])
    sg = [ip for ip in range(n_main) if R["label"][ip] == 2]
    tasks = [(ip, s) for ip in sg for s in NEW_SEEDS]
    with Pool(WORKERS) as mp:
        res = dict(zip(tasks, mp.map(capacity.cap_task, tasks, chunksize=1)))
    print(f"{len(sg)} points, seeds {NEW_SEEDS}: capacities done [{time.time() - t0:.0f} s]", flush=True)
    new = np.array([[res[ip, s][0] for s in NEW_SEEDS] for ip in sg])               # (point, seed, gen, M, s)
    old = R["raw"][sg]
    pred, Z, s_n = R["pred"][sg], R["Z"][sg], R["s_n"][sg]
    meas = new.mean(axis=1); se = new.std(axis=1, ddof=1) / np.sqrt(2)
    base = (Z <= capacity.N / 20)[:, :, None, None] & (s_n >= 10.0)[:, :, None, None] & np.isfinite(pred)
    dom = base & (meas >= 10.0) & (Z >= 1.0)[:, :, None, None]
    dev = meas - pred; rel = dev / meas; tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5)
    nb = int((np.abs(dev)[dom] > tol[dom]).sum()); rms = float(np.sqrt(np.mean(rel[dom] ** 2)))
    ok_b = nb == 0 and rms <= 0.04
    print(f"Z >= 1, two further seeds: {int(dom.sum())} settings at {int(np.any(dom, axis=(1, 2, 3)).sum())} grid points; outside the band {nb}; r.m.s. relative deviation {rms:.4f};"
          f" mean signed {rel[dom].mean():+.4f}; largest {np.max(np.abs(rel[dom])):.4f} ->",
          "every setting within the band, r.m.s. at most 4 %" if ok_b else "not every setting within the band, or r.m.s. above 4 %")
    for k, g, iM, i_s in np.argwhere(dom & (np.abs(dev) > tol))[:40]:
        print(f"   outside: {pts[sg[k]]}, n {g + 1}, M {capacity.MS[iM]}, s {capacity.S_VALUES[i_s]}: measured {meas[k, g, iM, i_s]:.2f} ± {se[k, g, iM, i_s]:.2f},"
              f" predicted {pred[k, g, iM, i_s]:.2f} (Z {Z[k, g]:.2f})")
    T0 = np.array([pts[i][0] for i in sg])
    print("   by T0: number of settings, mean signed, r.m.s., largest")
    for T in np.unique(T0):
        d = rel[T0 == T][dom[T0 == T]]
        if d.size:
            print(f"     T0 = {T:.1f}: {d.size:5d} {d.mean():+.4f} {np.sqrt(np.mean(d ** 2)):.4f} {np.max(np.abs(d)):.4f}")

    all4 = np.concatenate([old, new], axis=1)                                       # (point, 4 seeds, gen, M, s)
    m4 = all4.mean(axis=1); se4 = all4.std(axis=1, ddof=1) / 2.0
    low = base & (m4 >= 10.0) & (Z < 1.0)[:, :, None, None]
    rel4 = (m4 - pred) / m4
    bias = float(rel4[low].mean())
    ok_c = abs(bias) <= 0.02
    print(f"Z < 1, four seeds: {int(low.sum())} settings; mean signed relative deviation {bias:+.4f}; r.m.s. {np.sqrt(np.mean(rel4[low] ** 2)):.4f};"
          f" largest {np.max(np.abs(rel4[low])):.4f}; outside max(6 %, 2 s.e., 0.5): {int((np.abs(m4 - pred)[low] > np.maximum(np.maximum(0.06 * m4, 2 * se4), 0.5)[low]).sum())} ->",
          "mean within +-2 %" if ok_c else "mean beyond +-2 %")
    scat = all4.std(axis=1, ddof=1) / m4                                            # relative scatter between seeds
    ncr = 1024 * Z                                                                  # sign changes per seed in the 1024 features
    print("   Z < 1, by number of sign changes in the 1024 features of one seed:"
          " settings, mean signed deviation (4 seeds), r.m.s., largest, median relative scatter between seeds")
    for lo, hi in ((0, 150), (150, 300), (300, 600), (600, 1024)):
        s_ = low & ((ncr >= lo) & (ncr < hi))[:, :, None, None]
        if s_.any():
            print(f"     {lo:4d}..{hi:4d}: {int(s_.sum()):4d} {rel4[s_].mean():+.4f} {np.sqrt(np.mean(rel4[s_] ** 2)):.4f} {np.max(np.abs(rel4[s_])):.4f} {np.median(scat[s_]):.4f}")
    print("summary: Z >= 1 within the band:", "yes" if ok_b else "no", "| bias for Z < 1 within +-2 %:", "yes" if ok_c else "no")
    np.savez_compressed("../results/phase_capacity_second_pools.npz", points=np.array([pts[i] for i in sg]), new=new, meas4=m4, se4=se4, domain_b=dom, domain_low=low)
    print(f"total time {time.time() - t0:.0f} s")
