"""Capacity under sampling noise: the crossing prediction with feature-dependent noise, against measurement.

The paper reads every feature with additive noise of fixed variance s^2. A feature is an equilibrium
correlation of two spins; estimated from R independent samples of the spin product it has noise
variance (1 - f_i(x)^2) / R, which vanishes where the feature is saturated. The capacity is then
C = tr[(G + D/R)^+ G], D = diag <1 - f_i^2>_x (controls.py measures it in one window). This script
computes the crossing prediction with the noise of each feature taken from its steps and compares it
with measured capacities.

Prediction (nothing is fitted). A rounded step tanh[a (x - x0)] contributes
    V_a = mu int dx sech^2[a (x - x0)] / R = 2 mu / (|a| R)
to the noise variance of its feature. With feature-dependent noise the leave-one-out weight of a
step of slope a on a feature with j other steps becomes (independent errors; here without a fixed
part, s = 0)
    g(a, x) = sum_j Pois(j; Z) / (V_a + psi(a, x) + j (Vbar + psibar)),
    psi(a, x) = (1/M) int dk/(2 pi) mu P~_a(k) / (w(k, x) + 1/M),
    w(k, x) = mu nu <P~_a(k) g>_x ,      C = int dx int dk/(2 pi) w / (w + 1/M),
bars denoting means over crossings. This is hsg._steps_solve with its equations multiplied by s^2
and the constant part of the noise set to zero (function capacity_sampling below). Crossing
statistics as in capacity_comparison.py: pooled calibration of crossing_statistics.py at the same
generation, sign kernel of generation max(n, 14), seven nodes, 100 slope classes.

Measurement. The measurement pools of capacity_comparison.py and calibration_replicas.py are
generated again from their seeds ([91, temperature index, window index, 32768, seed], seeds 0..5 at
both temperatures; three windows eps = 0.03, 0.1, 0.3; N = 8192 midpoints; M = 64, 256, 1024 in
disjoint blocks of the first 1024 members), and C = tr[(G + D/R)^+ G] is evaluated for R = 25, 100,
400 as in controls.sample_pool. The run stops unless the additive-noise capacities of every pool equal
the stored ones (capacity_comparison, calibration_replicas; rtol 1e-7) and the sampling-noise
capacities of the window T0 = 0.3, eps = 0.1 equal those stored by controls.py (rtol 1e-7).

Domain. Generations with Kbar_n(T0) >= 10 and 1 <= Z <= N/20 (stored values of
capacity_comparison.py), and with step widths resolved by the input grid:
    A_n * (2/N) <= 1,   A_n = r.m.s. slope dK/dx at the zeros at the window centre (calibration).
The last condition is needed because the measured D is a sum of sech^2 over the grid; it reproduces
the integral that defines V_a only when the grid spacing does not exceed the step width (for
a * spacing = 1 the quadrature error is below 1e-3; at 4 it is about 8 %). It leaves generations up
to 20, 18, 17 (T0 = 0.3) and 21, 19, 17 (T0 = 0.5) for eps = 0.03, 0.1, 0.3. Settings: all M and R
of these generations with measured mean capacity >= 10.

Band of agreement of a setting: max(6 % of C_meas, 2 s.e., 0.5), mean and standard error over the six
pools. Printed per temperature: number of settings, settings outside the band, r.m.s., mean signed
and largest relative deviation; the same on the generations excluded by the grid condition, and by
R, M and window; the mean measured noise variance per feature, <D_ii>, against the step value
int dx mu 2 rho_0; a variant in which every step carries the mean noise variance (V_a replaced by
Vbar, feature noise (j + 1) Vbar); and the additive-noise prediction at the matched level
s^2 = <D_ii> / R.

Writes ../results/sampling_noise.npz. Needs capacity_comparison.npz, calibration_replicas.npz and
controls.npz in ../results. Run from this folder (about 50 min with 9 worker processes):
    python sampling_noise.py check
    VECLIB_MAXIMUM_THREADS=1 python sampling_noise.py > ../results/sampling_noise_log.txt
`check` verifies that capacity_sampling with V = 0 and a constant noise s^2 reproduces
hsg.capacity_steps(centre=False).
"""
import sys
import time
from multiprocessing import Pool
import numpy as np
import hsg
import capacity_comparison as cc

RESULTS = "../results"
REPEATS = np.array([25, 100, 400])
EPS, MS, S_VALUES, DEPTH, N, P, MMAX = cc.EPS, cc.MS, cc.S_VALUES, cc.DEPTH, cc.N0, cc.P, cc.MMAX
WORKERS = 9


def capacity_sampling(sp, M, R=None, s=0.0, uniform=False, iters=4000):
    """Capacity of M features whose noise variance is s^2 + sum over their steps of 2 mu / (|a| R).
    R = None: no step noise (then s > 0 is required and the result is capacity_steps(centre=False)).
    uniform=True: every step carries the mean step noise."""
    k = sp.k
    wk = np.zeros_like(k)
    dl = np.diff(np.log(k)); wk[1:] += 0.5 * k[1:] * dl; wk[:-1] += 0.5 * k[:-1] * dl
    jmax = int(sp.Z + 12.0 * np.sqrt(sp.Z) + 25)
    j = np.arange(jmax + 1)
    pj = np.exp(j * np.log(sp.Z) - sp.Z - np.cumsum(np.concatenate([[0.0], np.log(np.arange(1, jmax + 1))])))
    nodew = sp.w * sp.nu / np.sum(sp.w * sp.nu)
    Pk = sp.step_P * sp.mu[:, None, None]
    V = np.zeros(sp.step_w.shape) if R is None else 2.0 * sp.mu[:, None] / (np.array(sp.step_a) * R)
    Vbar = float(np.sum(nodew[:, None] * sp.step_w * V))
    if uniform:
        V = np.full(sp.step_w.shape, Vbar)
    psi = np.full(sp.step_w.shape, 1e-3)
    for _ in range(iters):
        psibar = float(np.sum(nodew[:, None] * sp.step_w * psi))
        g = np.sum(pj[None, None, :] / (s * s + psi[:, :, None] + V[:, :, None] + j[None, None, :] * (psibar + Vbar)), axis=2)
        w = sp.nu[:, None] * np.sum((sp.step_w * g)[:, :, None] * Pk, axis=1)
        den = w + 1.0 / M
        new = (np.sum(Pk / den[:, None, :] * wk[None, None, :], axis=2) + Pk[:, :, 0] / den[:, None, 0] * k[0]) / (np.pi * M)
        done = np.max(np.abs(new - psi) / (new + 1e-300)) < 1e-8
        psi = new if done else 0.5 * psi + 0.5 * new
        if done:
            break
    else:
        raise RuntimeError("capacity_sampling did not converge")
    f = w / (w + 1.0 / M)
    return float(np.sum(sp.w * (np.sum(f * wk[None, :], axis=1) + f[:, 0] * k[0])) / np.pi)


def spectrum(ir, ie, g):
    A = np.load(cc.RUNS[ir]["kernel"])
    xg, wg = A["xg"], A["wg"]; pK0 = A["pK0"].mean(axis=0); quant = A["quant"]; eps = EPS[ie]
    nu0 = (A["pK0"] * A["absa"]).mean(axis=0)[:, 3]; flip = A["flip"].mean(axis=0)
    gk = max(g, 13)
    nodes = [(wg[m], 0.5, pK0[g, 7 * ie + m], quant[g, 7 * ie + m] * eps / (1.0 + eps * xg[m])) for m in range(7)]
    sp = hsg.CrossingSpectrum(nodes, kernel=(nu0[gk] * A["deltas"], 1.0 - 2.0 * flip[gk]))
    slope_rms = float(np.sqrt(np.mean(quant[g, 7 * ie + 3].astype(float) ** 2)) * eps)
    noise_mean = float(np.sum(wg * 0.5 * 2.0 * pK0[g, 7 * ie:7 * ie + 7]))          # int dx mu 2 rho_0
    return sp, slope_rms, noise_mean


def predict_task(args):
    ir, ie, g = args
    sp, slope_rms, noise_mean = spectrum(ir, ie, g)
    out = np.zeros((3, len(MS), len(REPEATS)))                       # steps, uniform noise, additive baseline
    for iM, M in enumerate(MS):
        for iR, R in enumerate(REPEATS):
            out[0, iM, iR] = capacity_sampling(sp, M, R)
            out[1, iM, iR] = capacity_sampling(sp, M, R, uniform=True)
            out[2, iM, iR] = sp.capacity_steps(M, np.sqrt(noise_mean / R), centre=False)
    return out, slope_rms, noise_mean


def measure_task(args):
    """One measurement pool: additive-noise capacities (replay) and sampling-noise capacities."""
    ir, ie, seed = args
    x = -1.0 + (2.0 * np.arange(N) + 1.0) / N
    S = np.zeros((DEPTH, MMAX, MMAX)); m1 = np.zeros((DEPTH, MMAX)); deficit = np.zeros((DEPTH, MMAX))

    def visit(g, i, K):
        f = np.tanh(K[:, :MMAX])
        S[g - 1] += f.T @ f; m1[g - 1] += f.sum(axis=0)
        deficit[g - 1] += ((1.0 - f) * (1.0 + f)).sum(axis=0)

    hsg.pool_columns([91, ir, ie, P, seed], P, DEPTH, cc.RUNS[ir]["T0"] * (1.0 + EPS[ie] * x), visit, max(1, 2_000_000 // P))
    add = np.zeros((DEPTH, len(MS), len(S_VALUES))); samp = np.zeros((DEPTH, len(MS), len(REPEATS)))
    for g in range(DEPTH):
        cov = S[g] / N - np.outer(m1[g] / N, m1[g] / N); d = deficit[g] / N
        for iM, M in enumerate(MS):
            for low in range(0, MMAX, M):
                sl = slice(low, low + M); block = cov[sl, sl]
                ev = np.maximum(np.linalg.eigvalsh(block), 0.0)
                add[g, iM] += [np.sum(ev / (ev + s * s)) for s in S_VALUES]
                if np.min(d[sl]) < 1e-10:                            # a feature without noise: pseudoinverse
                    for iR, R in enumerate(REPEATS):
                        v, u = np.linalg.eigh(block + np.diag(d[sl] / R))
                        keep = v > M * np.finfo(float).eps * v[-1]; basis = u[:, keep]
                        samp[g, iM, iR] += np.sum((basis * (block @ basis)).sum(axis=0) / v[keep])
                else:
                    sd = np.sqrt(d[sl])
                    ev = np.maximum(np.linalg.eigvalsh(block / sd[:, None] / sd[None, :]), 0.0)
                    samp[g, iM] += np.sum(ev[:, None] / (ev[:, None] + 1.0 / REPEATS), axis=0)
            add[g, iM] /= MMAX // M; samp[g, iM] /= MMAX // M
    return add, samp, deficit.mean(axis=1) / N


def stats(meas, se, pred, dom):
    n = int(dom.sum())
    if n == 0:
        return dict(n=0, nbad=0, rms=np.nan, mean=np.nan, worst=np.nan)
    dev = meas - pred; tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5); rel = dev / meas
    return dict(n=n, nbad=int((np.abs(dev)[dom] > tol[dom]).sum()), rms=float(np.sqrt(np.mean(rel[dom] ** 2))),
                mean=float(np.mean(rel[dom])), worst=float(np.max(np.abs(rel[dom]))))


def line(name, st):
    if st["n"] == 0:
        return f"{name}: no settings"
    return (f"{name}: {st['n']} settings; outside the band {st['nbad']}; r.m.s. {100 * st['rms']:.2f} %; mean signed"
            f" (measured - predicted) {100 * st['mean']:+.2f} %; largest {100 * st['worst']:.1f} %")


def check():
    t0 = time.time()
    for ir, ie, g in ((0, 1, 13), (1, 2, 15)):
        sp, _, _ = spectrum(ir, ie, g)
        for M, s in ((64, 0.05), (1024, 0.2), (256, 0.8)):
            a, b = capacity_sampling(sp, M, None, s), sp.capacity_steps(M, s, centre=False)
            np.testing.assert_allclose(a, b, rtol=1e-6)
            print(f"T index {ir}, eps {EPS[ie]}, n {g + 1}, M {M}, s {s}: {a:.6f} = {b:.6f}")
    print(f"identity with capacity_steps holds [{time.time() - t0:.0f} s]")


def run():
    t0 = time.time()
    ref = np.load(RESULTS + "/capacity_comparison.npz")
    extra = np.load(RESULTS + "/calibration_replicas.npz")["extra_caps"]
    stored_controls = np.load(RESULTS + "/controls.npz")["samples"]
    mtasks = [(ir, ie, seed) for ir in range(2) for ie in range(len(EPS)) for seed in range(6)]
    ptasks = [(ir, ie, g) for ir in range(2) for ie in range(len(EPS)) for g in range(DEPTH)
              if ref[f"Kbar_T{cc.RUNS[ir]['T0']:g}"][g] >= 10.0 and 1.0 <= ref[f"Z_T{cc.RUNS[ir]['T0']:g}"][ie, g] <= N / 20]
    with Pool(WORKERS) as mp:
        pres = dict(zip(ptasks, mp.map(predict_task, ptasks, chunksize=1)))
        print(f"{len(ptasks)} predictions done [{time.time() - t0:.0f} s]", flush=True)
        mres = {}
        for task, r in zip(mtasks, mp.imap(measure_task, mtasks, chunksize=1)):
            mres[task] = r
            print(f"pool {task} done [{time.time() - t0:.0f} s]", flush=True)

    save, within = {}, {}
    for ir in range(2):
        T0 = cc.RUNS[ir]["T0"]; tag = f"T{T0:g}"
        stored = ref[f"caps_seed_{tag}"] if ir == 0 else np.concatenate([ref[f"caps_seed_{tag}"], extra], axis=0)
        add = np.array([[mres[ir, ie, s][0] for ie in range(len(EPS))] for s in range(6)])
        np.testing.assert_allclose(add, stored, rtol=1e-7)
        caps = np.array([[mres[ir, ie, s][1] for ie in range(len(EPS))] for s in range(6)])     # (pool, eps, n, M, R)
        if ir == 0:
            np.testing.assert_allclose(caps[:, 1], stored_controls[:, 0, :, :, 1:], rtol=1e-7)
        dmeas = np.array([[mres[ir, ie, s][2] for ie in range(len(EPS))] for s in range(6)]).mean(axis=0)   # (eps, n)
        print(f"\n================ T0 = {T0}: regenerated pools equal the stored capacities ================")
        meas = caps.mean(axis=0); se = caps.std(axis=0, ddof=1) / np.sqrt(6.0)
        shape = meas.shape
        pred = np.full((3,) + shape, np.nan); slope = np.full(shape[:2], np.nan); dstep = np.full(shape[:2], np.nan)
        for (jr, ie, g), (out, a_rms, nm) in pres.items():
            if jr == ir:
                pred[:, ie, g] = out; slope[ie, g] = a_rms; dstep[ie, g] = nm
        base = np.isfinite(slope)[:, :, None, None] & (meas >= 10.0)                 # Kbar and Z conditions, C >= 10
        fine = (slope * 2.0 / N <= 1.0)[:, :, None, None]
        dom = base & fine
        st = stats(meas, se, pred[0], dom)
        ok = st["n"] >= 40 and st["nbad"] == 0 and st["rms"] <= 0.04
        within["T0 = 0." + "35"[ir]] = ok
        print("--- domain ---")
        print(line("prediction with step noise, Kbar >= 10, 1 <= Z <= N/20, A_n 2/N <= 1, C >= 10", st)
              + " -> " + ("at least 40 settings, all inside the band, r.m.s. <= 4 %" if ok else "not all of: at least 40 settings, all inside the band, r.m.s. <= 4 %"))
        print("--- further comparisons ---")
        print(line("same prediction on the generations excluded by the grid condition", stats(meas, se, pred[0], base & ~fine)))
        print(line("variant: every step carries the mean step noise (domain)", stats(meas, se, pred[1], dom)))
        print(line("additive-noise prediction at s^2 = <D>/R (domain)", stats(meas, se, pred[2], dom)))
        for iR, R in enumerate(REPEATS):
            d = dom & (np.arange(len(REPEATS))[None, None, None, :] == iR)
            print(line(f"   R = {R}", stats(meas, se, pred[0], d)))
        for iM, M in enumerate(MS):
            d = dom & (np.arange(len(MS))[None, None, :, None] == iM)
            print(line(f"   M = {M}", stats(meas, se, pred[0], d)))
        for ie, eps in enumerate(EPS):
            d = dom & (np.arange(len(EPS))[:, None, None, None] == ie)
            print(line(f"   eps = {eps}", stats(meas, se, pred[0], d)))
        print("generation table: eps, n, A_n 2/N, noise variance per feature measured / from steps, then for M = 64, 256, 1024"
              " at R = 25 and 400: measured ± s.e. / predicted")
        for ie, eps in enumerate(EPS):
            for g in range(DEPTH):
                if np.isfinite(slope[ie, g]):
                    row = f"  {eps:5} {g + 1:3d} {slope[ie, g] * 2 / N:7.3f}{'' if fine[ie, g, 0, 0] else '*'} {dmeas[ie, g] / dstep[ie, g]:6.3f} |"
                    for iM in range(len(MS)):
                        for iR in (0, 2):
                            row += f" {meas[ie, g, iM, iR]:7.1f} ± {se[ie, g, iM, iR]:4.1f} / {pred[0, ie, g, iM, iR]:7.1f}"
                        row += " |"
                    print(row)
        print("  (* excluded by the grid condition)")
        dev = meas - pred[0]; tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5)
        bad = np.argwhere(dom & (np.abs(dev) > tol))
        print(f"settings outside the band: {len(bad)}" + (" (first 30)" if len(bad) > 30 else ""))
        for ie, g, iM, iR in bad[:30]:
            print(f"   eps {EPS[ie]}, n {g + 1}, M {MS[iM]}, R {REPEATS[iR]}: measured {meas[ie, g, iM, iR]:.2f} ± {se[ie, g, iM, iR]:.2f}, predicted {pred[0, ie, g, iM, iR]:.2f}")
        save.update({f"caps_{tag}": caps, f"meas_{tag}": meas, f"se_{tag}": se, f"pred_{tag}": pred, f"dom_{tag}": dom,
                     f"base_{tag}": base, f"slope_{tag}": slope, f"dmeas_{tag}": dmeas, f"dstep_{tag}": dstep})
    print("\nsummary (at least 40 settings, all inside the band, r.m.s. <= 4 %):", " | ".join(f"{k} {'yes' if v else 'no'}" for k, v in sorted(within.items())))
    print("both temperatures:", "yes" if all(within.values()) else "no")
    np.savez_compressed(RESULTS + "/sampling_noise.npz", eps=np.array(EPS), Ms=np.array(MS), repeats=REPEATS, **save)
    print(f"total time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    check() if len(sys.argv) > 1 and sys.argv[1] == "check" else run()
