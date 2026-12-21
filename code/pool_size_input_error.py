"""Dependence of the capacity with input error on the size of the pool.

Everything as in input_error.py (same grid, windows, generations, M, s, r, three pools per window)
except the pool size: P = 8192 instead of 32768, seeds [33, window, 8192, seed]. The capacities are
compared with those stored in ../results/input_error.npz on the domains of the two comparisons of the
reduction by common and by independent errors stored there: mean signed and RMS relative difference
between P = 8192 and P = 32768, and the fraction of settings that differ by more than
max(4 %, 3 combined s.e.); the same for r = 0.1 and for the capacity without input error.
Arrays: ../results/pool_size_input_error.npz.

Run from code/ after input_error.py (about 4 minutes with six worker processes):
    python pool_size_input_error.py | tee ../results/pool_size_input_error_log.txt
"""
import time
from multiprocessing import Pool
import numpy as np
import input_error as base

base.P = 8192                                # the only change (also in the workers: this line runs on import)
WORKERS = 6

if __name__ == "__main__":
    t0 = time.time()
    tasks = [(ie, s) for ie in range(len(base.EPS)) for s in base.SEEDS]
    with Pool(WORKERS) as mp:
        res = dict(zip(tasks, mp.imap(base.cap_task, tasks, chunksize=1)))
    print(f"pool {base.P}: features and capacities done [{time.time() - t0:.0f} s]", flush=True)
    raw = np.array([[res[ie, s][0] for s in base.SEEDS] for ie in range(len(base.EPS))])   # (eps, seed, gen, r, type, M, s)
    small, small_se = base.mean_se(np.swapaxes(raw, 0, 1))                                # (eps, gen, r, type, M, s)
    R = np.load("../results/input_error.npz")
    big, big_se = R["meas"], R["se"]
    rel = (small - big) / big
    tol = np.maximum(0.04 * big, 3.0 * np.sqrt(small_se ** 2 + big_se ** 2))
    out = np.abs(small - big) > tol
    ok = True
    for it, (name, key) in enumerate((("common", "domain_common"), ("independent", "domain_independent"))):
        dom = R[key]                                                                    # (eps, gen, r, M, s), r without the noise-free entry
        d = rel[:, :, 1:, it][dom]; frac = out[:, :, 1:, it][dom].mean()
        good = abs(d.mean()) <= 0.015 and frac <= 0.05
        ok = ok and good
        print(f"pool size, {name} error, {int(dom.sum())} settings: mean signed relative difference {d.mean():+.4f}, r.m.s. {np.sqrt(np.mean(d ** 2)):.4f},"
              f" largest {np.max(np.abs(d)):.4f}, fraction outside max(4 %, 3 s.e.) {frac:.4f} ->", "mean within 1.5 %, at most 5 % outside" if good else "mean beyond 1.5 % or more than 5 % outside")
        m_ = big[:, :, 4, it]; sel = (R["Z"] <= base.N / 20)[:, :, None, None] & (m_ >= 5.0) & (m_ <= 0.9 * big[:, :, 0, it])
        print(f"   r = 0.1 ({int(sel.sum())} settings): mean {rel[:, :, 4, it][sel].mean():+.4f}, r.m.s. {np.sqrt(np.mean(rel[:, :, 4, it][sel] ** 2)):.4f},"
              f" fraction outside {out[:, :, 4, it][sel].mean():.4f}")
    sel = (R["Z"] <= base.N / 20)[:, :, None, None] & (big[:, :, 0, 0] >= 10.0)
    print(f"no input error, C >= 10 ({int(sel.sum())} settings): mean {rel[:, :, 0, 0][sel].mean():+.4f},"
          f" r.m.s. {np.sqrt(np.mean(rel[:, :, 0, 0][sel] ** 2)):.4f}, fraction outside {out[:, :, 0, 0][sel].mean():.4f}")
    print("summary: both kinds of error within these limits:", "yes" if ok else "no")
    np.savez_compressed("../results/pool_size_input_error.npz", meas_small_pool=small, se_small_pool=small_se, P=base.P)
    print(f"total time {time.time() - t0:.0f} s")
