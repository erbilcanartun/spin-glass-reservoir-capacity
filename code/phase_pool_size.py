"""Dependence of the capacity over the phase diagram on the size of the pool, at J0 != 0 and at other
temperatures.

Everything as in phase_capacity.py (same grid of inputs, generations, M, s, two seeds per point) except
the pool: P = 8192 instead of 32768, seeds [42, point index, 8192, seed], at eight points,
(T0, J0) = (0.1, 0.5), (0.2, 0.0), (0.3, 0.6), (0.4, 0.3),
(0.6, 0.6), (0.7, 0.1), (0.8, 0.4), (1.0, 0.6). Points that phase_flow.py does not label SG are dropped.

Comparison (same form as in pool_size_input_error.py): over the settings with Z <= N/20 and capacity
>= 10 at P = 32768 (all generations, M, s), the mean signed relative difference between P = 8192 and
P = 32768 and the fraction of settings outside max(4 %, 3 combined s.e.); agreement means a mean within
1.5 % and at most 5 % outside. Arrays: ../results/phase_pool_size.npz.

Run from code/ after phase_capacity.py (about 1 minute with eight worker processes):
    python phase_pool_size.py | tee ../results/phase_pool_size_log.txt
"""
import time
from multiprocessing import Pool
import numpy as np
import phase_capacity as capacity

capacity.P = 8192                            # the only change (also in the workers: this line runs on import)
CHOSEN = [(0.1, 0.5), (0.2, 0.0), (0.3, 0.6), (0.4, 0.3), (0.6, 0.6), (0.7, 0.1), (0.8, 0.4), (1.0, 0.6)]
WORKERS = 8

if __name__ == "__main__":
    t0 = time.time()
    R = np.load("../results/phase_capacity.npz")
    pts = [(float(a), float(b)) for a, b in R["points"]]
    idx = [pts.index(p) for p in CHOSEN if R["label"][pts.index(p)] == 2]
    print("points used (labelled SG):", [pts[i] for i in idx], "| dropped:", [p for p in CHOSEN if pts.index(p) not in idx])
    tasks = [(ip, s) for ip in idx for s in capacity.SEEDS]
    with Pool(WORKERS) as mp:
        res = dict(zip(tasks, mp.map(capacity.cap_task, tasks, chunksize=1)))
    print(f"pool {capacity.P}: capacities done [{time.time() - t0:.0f} s]", flush=True)
    raw = np.array([[res[ip, s][0] for s in capacity.SEEDS] for ip in idx])            # (point, seed, gen, M, s)
    small = raw.mean(axis=1); small_se = raw.std(axis=1, ddof=1) / np.sqrt(raw.shape[1])
    big, big_se = R["meas"][idx], R["se"][idx]
    dom = (R["Z"][idx] <= capacity.N / 20)[:, :, None, None] & (big >= 10.0)
    rel = (small - big) / big
    out = np.abs(small - big) > np.maximum(0.04 * big, 3.0 * np.sqrt(small_se ** 2 + big_se ** 2))
    for k, ip in enumerate(idx):
        d = rel[k][dom[k]]
        print(f"  {pts[ip]}: {d.size:4d} settings, mean signed {d.mean():+.4f}, r.m.s. {np.sqrt(np.mean(d ** 2)):.4f}, largest {np.max(np.abs(d)):.4f},"
              f" outside {int(out[k][dom[k]].sum())}")
    d = rel[dom]; frac = out[dom].mean()
    ok = abs(d.mean()) <= 0.015 and frac <= 0.05
    print(f"pool size: {int(dom.sum())} settings, mean signed relative difference {d.mean():+.4f}, r.m.s. {np.sqrt(np.mean(d ** 2)):.4f},"
          f" largest {np.max(np.abs(d)):.4f}, fraction outside max(4 %, 3 s.e.) {frac:.4f} ->", "mean within 1.5 %, at most 5 % outside" if ok else "mean beyond 1.5 % or more than 5 % outside")
    np.savez_compressed("../results/phase_pool_size.npz", points=np.array([pts[i] for i in idx]), meas_small_pool=small, se_small_pool=small_se, P=capacity.P)
    print(f"total time {time.time() - t0:.0f} s")
