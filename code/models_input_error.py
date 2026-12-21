"""The precision limit for the other bond distributions and lattices: the calculation of input_error.py
for every model of models_statistics.py.

Setting as in input_error.py: T = T0 (1 + eps x + sigma eta), eps = 0.1, r = sigma / eps; the reservoir sees
x' = x + r eta; "common" = one error for all features, "independent" = one per feature; read-out
noise s; target any zero-mean function of the intended input x; C = tr[(Sigma + s^2)^-1 B]
(hsg.NoisyTemperature, hsg.noise_capacity_blocks; population values, no sampling of eta).
Measured: every model of models_statistics.py at its T0, pool P = 32768, grid of N = 4096 inputs extended by
1024 points on each side, generations 5..20 (b = 2) or 3..13 (b = 3), M = 256 and 1024 from the first
1024 members, s = 0.05 and 0.2, r = 0.01, 0.03, 0.1, two seeds [65, model, P, seed]. Features stored
as float16 (as in input_error.py).
Predicted (nothing fitted): hsg.capacity_temperature_noise, fed with the zero statistics of the model
(models_statistics.py) and a sign kernel, "ref" (crossing_statistics.py, generation 24), "own"
(models_statistics.py) or "Poisson", as in models_capacity.py; for common noise the capture fraction
times the exact bound (as in input_error.py). The kernel used in the comparisons is "ref" for ref, pmJ,
uni, lap and "own" for d4, b3, b3pmJ, d26.

Printed comparisons (forms and tolerances as in input_error.py):
 consistency  ref against the stored values of input_error.py (grid 8192, other seeds; eps = 0.1,
              generations 7..20, r = 0, 0.01, 0.03, 0.1, both noise types, M = 256 and 1024, s = 0.05
              and 0.2): on the points with capacity >= 5 there, mean signed relative difference within
              1.5 % and at most 5 % of the points outside max(4 %, 3 combined s.e.). This also shows
              whether the grid of 4096 inputs used here is fine enough for M = 1024.
 bound        (a) every measured common-noise capacity (all models, d2 included, generations, seeds,
              M, s, r) is <= C_max(r) = hsg.precision_bound(r, N) (relative slack 1e-9).
              (b) saturation: for r = 0.01, 0.03, 0.1 and every model except d2, the largest value over
              generations of the seed-averaged common-noise capacity at M = 1024, s = 0.05 is
              >= 0.95 C_max(r).
              (c) control: for d2 the same quantity is <= 0.25 C_max(r) for r = 0.01 and 0.03.
 common noise  prediction C_pred|0 = C_meas(r = 0) * C_pred(r) / C_pred(0), per seed. Domain: r <= 0.03,
              generations with s_n(T0) >= 10 and Z <= N/20 (Kac-Rice), measured C(r) >= 5 and
              C_meas(r) <= 0.9 C_meas(0); all M, s. For each model except d2: every point within
              max(6 % of C_meas(r), 2 s.e., 0.5) of the prediction and r.m.s. relative deviation <= 4 %.
 independent noise  the same form, domain and tolerances.
Also printed: the other kernels; r = 0.1; the generation of the largest capacity.

Reads ../results/models_statistics.npz, crossing_statistics.npz and input_error.npz; writes
../results/models_input_error.npz.
Run from code/ after models_statistics.py (about 23 minutes with 8 worker processes):
    python models_input_error.py | tee ../results/models_input_error_log.txt
"""
import time
from multiprocessing import Pool
import numpy as np
import hsg
import models_statistics as ms
import models_capacity as mc

N, PAD = (1024, 256) if ms.DRY else (4096, 1024)
P = 8192 if ms.DRY else 32768
SEEDS = (0, 1)
MS = (256, 1024)
MMAX = 1024
S_VALUES = np.array([0.05, 0.2])
RS = (0.01, 0.03, 0.1)
DMAX = ms.DMAX
WORKERS = 8
H = 2.0 / N
XGRID = -1.0 + (2.0 * np.arange(-PAD, N + PAD) + 1.0) / N
VARIANTS = ("ref", "own", "Poisson")
KERNEL_USED = {"ref": 0, "pmJ": 0, "uni": 0, "lap": 0, "d4": 1, "b3": 1, "b3pmJ": 1, "d26": 1}


def first_gen(lat):
    return 5 if lat[0] == 2 else 3


def cap_task(args):
    im, seed = args
    name, lat, dist, depth = ms.MODELS[im]
    T0 = float(np.load(f"{ms.OUT}/models_statistics.npz")["T0"][im])
    g0 = first_gen(lat)
    F = np.zeros((depth - g0 + 1, N + 2 * PAD, MMAX), dtype=np.float16)

    def visit(g, i, K):
        if g >= g0:
            F[g - g0, i:i + K.shape[0]] = np.tanh(K[:, :MMAX])

    hsg.pool_columns_g([65 + ms.SEED_SHIFT, im, P, seed], P, depth, T0 * (1.0 + ms.EPS * XGRID), visit,
                       max(1, 8_000_000 // (P * lat[0] * lat[1])), lat, dist)
    caps = np.full((DMAX, len(RS) + 1, 2, len(MS), len(S_VALUES)), np.nan)        # r index 0 = no input error
    for ig in range(F.shape[0]):
        g = ig + g0 - 1
        nt = hsg.NoisyTemperature(F[ig], PAD)
        Fi = nt.Fg[PAD:PAD + N]
        Fi = Fi - Fi.mean(axis=0)
        S = Fi.T @ Fi / N
        caps[g, 0, 0], caps[g, 0, 1] = hsg.noise_capacity_blocks(S, S, MS, S_VALUES)
        for ir, r in enumerate(RS):
            Gp, B = nt.moments(hsg.noise_weights(r, H))
            caps[g, ir + 1, 0], caps[g, ir + 1, 1] = hsg.noise_capacity_blocks(Gp, B, MS, S_VALUES)
    return caps


def predict_task(args):
    im, g = args
    A = np.load(f"{ms.OUT}/models_statistics.npz"); B = np.load(mc.REFK)
    out = np.full((len(VARIANTS), len(RS) + 1, 3, len(MS), len(S_VALUES)), np.nan)
    if np.any(A["nnear"][im, :, g] < ms.NMIN) or not np.all(A["pK0"][im, :, g] > 0) or A["s"][im, :, g, 3].mean() < 3.0:
        return out
    xg, wg, eps = A["xg"], A["wg"], ms.EPS
    pK0 = A["pK0"][im].mean(axis=0)[g]; quant = A["quant"][im, g]
    nodes = [(wg[m], 0.5, pK0[m], quant[m] * eps / (1.0 + eps * xg[m])) for m in range(7)]
    nu_ref = (B["pK0"] * B["absa"]).mean(axis=0)[:, 3]; flip_ref = B["flip"].mean(axis=0)
    gk = max(g, mc.kernel_generation(A, im))
    kerns = ((nu_ref[23] * B["deltas"], 1.0 - 2.0 * flip_ref[23]), (A["nu0"][im, gk] * A["deltas"], 1.0 - 2.0 * A["flip"][im, gk]), None)
    for iv, kern in enumerate(kerns):
        sp = hsg.CrossingSpectrum(nodes, kernel=kern)
        for iM, M in enumerate(MS):
            for i_s, s in enumerate(S_VALUES):
                out[iv, 0, :2, iM, i_s] = hsg.capacity_temperature_noise(sp, M, s, 1e-9)[0]
                for ir, r in enumerate(RS):
                    out[iv, ir + 1, :, iM, i_s] = hsg.capacity_temperature_noise(sp, M, s, r)
    return out


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True, linewidth=220)
    A = np.load(f"{ms.OUT}/models_statistics.npz")
    names = list(A["names"]); nm = len(names); depths = A["depths"]
    tasks = [(im, s) for im in range(nm) for s in SEEDS]
    ptasks = [(im, g) for im in range(nm) if names[im] != "d2" for g in range(first_gen(ms.MODELS[im][1]) - 1, int(depths[im]))]
    order = sorted(range(len(tasks)), key=lambda k: -np.prod(ms.MODELS[tasks[k][0]][1]) * int(depths[tasks[k][0]]))
    with Pool(WORKERS) as mp:
        r_ = mp.map(cap_task, [tasks[k] for k in order], chunksize=1)
        res = dict(zip([tasks[k] for k in order], r_))
        print(f"features and capacities done [{time.time() - t0:.0f} s]", flush=True)
        pres = dict(zip(ptasks, mp.map(predict_task, ptasks, chunksize=2)))
    print(f"predictions done [{time.time() - t0:.0f} s]", flush=True)
    bound = np.array([hsg.precision_bound(r, N) for r in RS])
    raw = np.array([[res[im, s] for s in SEEDS] for im in range(nm)])                 # (model, seed, gen, r, type, M, s)
    meas = raw.mean(axis=1); se = raw.std(axis=1, ddof=1) / np.sqrt(len(SEEDS))
    pr = np.full((nm, DMAX, len(VARIANTS), len(RS) + 1, 3, len(MS), len(S_VALUES)), np.nan)
    for (im, g), o in pres.items():
        pr[im, g] = o

    def assemble(iv):
        p = np.full(meas.shape, np.nan)
        p[:, :, :, 0] = pr[:, :, iv, :, 0]; p[:, :, :, 1] = pr[:, :, iv, :, 1]
        p[:, :, 1:, 0] = pr[:, :, iv, 1:, 2] * bound[None, None, :, None, None]
        return p
    preds = [assemble(iv) for iv in range(len(VARIANTS))]
    s_n = A["s"].mean(axis=1)[:, :, 3]; Z = A["Z"]
    checks = {}
    print(f"pool {P}, grid {N} + 2 x {PAD}, seeds {SEEDS}; C_max(r) for r = {RS}: {np.round(bound, 3)}")
    for it, tname in enumerate(("common", "independent")):
        print(f"\n{tname} noise, M = 1024, s = 0.05: per model and generation, measured capacity for r = 0, {RS}")
        for im, n in enumerate(names):
            print(f"  {n}")
            for g in range(int(depths[im])):
                if np.isfinite(meas[im, g, 0, it, 1, 0]):
                    print(f"    {g + 1:3d} Z {Z[im, g]:8.3g} | " + " ".join(f"{meas[im, g, ir, it, 1, 0]:8.2f}" for ir in range(len(RS) + 1)))

    # ---- consistency with input_error.npz
    stored = np.load("../results/input_error.npz")
    if not ms.DRY:
        gi = np.arange(7, 21) - 7; ir_old = [0, 2, 3, 4]; iM_old = [1, 2]; is_old = [0, 2]
        old = stored["meas"][0][gi][:, ir_old][:, :, :, iM_old][..., is_old]; old_se = stored["se"][0][gi][:, ir_old][:, :, :, iM_old][..., is_old]
        new, new_se = meas[0, 6:20], se[0, 6:20]
        d0 = old >= 5.0
        rel0 = (new - old) / old
        out0 = np.abs(new - old) > np.maximum(0.04 * old, 3.0 * np.sqrt(new_se ** 2 + old_se ** 2))
        checks["consistency"] = bool(abs(rel0[d0].mean()) <= 0.015 and out0[d0].mean() <= 0.05)
        print(f"\nconsistency, ref against input_error: {int(d0.sum())} points; mean signed relative difference {rel0[d0].mean():+.4f}, r.m.s. {np.sqrt(np.mean(rel0[d0] ** 2)):.4f},"
              f" largest {np.max(np.abs(rel0[d0])):.4f}, fraction outside {out0[d0].mean():.4f}; within tolerance:", "yes" if checks["consistency"] else "no")
        for jM, M in enumerate(MS):
            sel = d0[:, :, :, jM]
            print(f"   M = {M}: {int(sel.sum())} points, mean signed {rel0[:, :, :, jM][sel].mean():+.4f}, largest {np.max(np.abs(rel0[:, :, :, jM][sel])):.4f}, outside {int(out0[:, :, :, jM][sel].sum())}")

    # ---- bound and saturation
    over = raw[:, :, :, 1:, 0] - bound[None, None, None, :, None, None] * (1.0 + 1e-9)
    bound_ok = bool(np.nanmax(over) <= 0.0)
    print(f"\nbound (a): largest measured common-noise capacity minus C_max(r) over {int(np.isfinite(over).sum())} values: {np.nanmax(over):+.4f}; at most zero:", "yes" if bound_ok else "no")
    saturated = control_ok = True
    for im, n in enumerate(names):
        c = meas[im, :, 1:, 0, 1, 0]                                                    # (gen, r) at M = 1024, s = 0.05
        top = np.nanmax(c, axis=0); at = np.nanargmax(c, axis=0) + 1
        print(f"   (b) {n:6s}: largest capacity over generations / C_max(r): {np.round(top / bound, 4)} at generation {at}")
        if n == "d2":
            control_ok = bool(np.all((top / bound)[:2] <= 0.25))
        else:
            saturated &= bool(np.all(top / bound >= 0.95))
    checks["bound and saturation"] = bound_ok and saturated and control_ok
    print("   (b) at least 0.95 C_max(r) in every model except d2:", "yes" if saturated else "no", "| (c) d2 at most a quarter of C_max(r):", "yes" if control_ok else "no")

    # ---- effect of common and independent noise
    inwin = ((Z <= N / 20) & (s_n >= 10.0))[:, :, None, None, None]                    # (model, gen, 1, 1, 1)
    small_r = np.array([r <= 0.03 for r in RS])
    summary = {}
    for it, (key, tname) in enumerate((("common noise", "common"), ("independent noise", "independent"))):
        m_ = meas[:, :, 1:, it]; m0_ = meas[:, :, :1, it]
        base = inwin & (m_ >= 5.0) & (m_ <= 0.9 * m0_)
        dm = base & small_r[None, None, :, None, None]
        okall = True
        print(f"\neffect of {tname} noise (r <= 0.03): per model and kernel: points, outside tolerance, r.m.s., mean signed, largest relative deviation")
        for im, n in enumerate(names):
            if n == "d2":
                continue
            for iv, v in enumerate(VARIANTS):
                p_ = preds[iv][:, :, 1:, it]; rho = p_ / preds[iv][:, :, :1, it]
                dseed = raw[:, :, :, 1:, it] - rho[:, None] * raw[:, :, :, :1, it]     # (model, seed, gen, r, M, s)
                dev = dseed.mean(axis=1); dse = dseed.std(axis=1, ddof=1) / np.sqrt(len(SEEDS))
                tol = np.maximum(np.maximum(0.06 * m_, 2 * dse), 0.5); rel = dev / m_
                d = dm[im] & np.isfinite(dev[im])
                nb = int((np.abs(dev[im])[d] > tol[im][d]).sum()); rms = float(np.sqrt(np.mean(rel[im][d] ** 2))) if d.any() else np.nan
                ok = bool(d.any() and nb == 0 and rms <= 0.04 and d.sum() == dm[im].sum())
                used = KERNEL_USED[n] == iv
                print(f"   {n:6s} {v:8s} {int(d.sum()):4d} {nb:3d} {rms:.4f} {np.mean(rel[im][d]) if d.any() else np.nan:+.4f} {np.max(np.abs(rel[im][d])) if d.any() else np.nan:.4f}"
                      f"  {'within' if ok else 'outside'}{'  <- kernel used' if used else ''}")
                if used:
                    okall &= ok; summary[key, n] = (int(d.sum()), nb, rms)
                    for g, ir, iM, i_s in np.argwhere(d & (np.abs(dev[im]) > tol[im]))[:15]:
                        print(f"        outside: n {g + 1}, r {RS[ir]}, M {MS[iM]}, s {S_VALUES[i_s]}: measured {m_[im, g, ir, iM, i_s]:.2f}, measured minus predicted {dev[im, g, ir, iM, i_s]:+.2f} ± {dse[im, g, ir, iM, i_s]:.2f} (Z {Z[im, g]:.2f})")
        checks[key] = okall
        print(f"{key}, within tolerance in every model:", "yes" if okall else "no")
    print("\nwithin tolerance:", " | ".join(f"{k}: {'yes' if v else 'no'}" for k, v in checks.items()))
    np.savez_compressed(f"{ms.OUT}/models_input_error.npz", names=np.array(names), Ms=np.array(MS), s_values=S_VALUES, rs=np.array(RS), N=N, bound=bound,
                        meas=meas, se=se, pred_ref=preds[0], pred_own=preds[1], pred_poisson=preds[2], Z=Z, s_n=s_n)
    print(f"total time {time.time() - t0:.0f} s")
