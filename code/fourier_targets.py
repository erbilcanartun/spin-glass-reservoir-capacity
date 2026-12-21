"""Explained fraction of single tones by the features of one block size, measured and predicted.

Features f_i = tanh K_i^(n)(T), T = T0 (1 + eps x), T0 = 0.3, x uniform on [-1, 1], read with noise s;
M features. Task: reproduce a target y(x) with a linear read-out. The targets are tones, y = cos(k x)
and sin(k x) (k / pi oscillations across the input range), 18 wave numbers from 4 to 1600 (geometric).
Measured: the fraction of the target that the best read-out explains, c^T (S + s^2)^-1 c / <y^2>
(population value on the grid; mean of the two phases and of the disjoint blocks of M among the first
1024 features); with a common input error r the same with the smoothed moments of input_error.py.
Pool 32768, grid 8192 + 2 x 1024, generations 7..23, eps = 0.1 and 0.3, seeds [54, window, pool, seed]
with seed 0, 1, 2, M = 64, 256, 1024, s = 0.05, 0.2, 0.8, r = 0, 0.01, 0.03.

Predicted, nothing fitted (hsg.tone_capture; ingredients from ../results/crossing_statistics.npz only,
as in input_error.py: density of K at zero, slopes at zero, sign kernel): the step-resolved capacity is
a sum over wave numbers of w / (w + s^2 / M); the explained fraction of a tone of wave number k is that
ratio at k, averaged over the window. With a common input error it is multiplied by the exact ceiling
of the target, <E[y | x']^2> / <y^2> (hsg.target_ceiling; about exp(-r^2 k^2)), the largest fraction
any function of the actual input can explain. The prediction does not contain the smooth part of
features that do not change sign: where a feature has fewer than one sign change in the window,
measured and predicted fractions can differ by much more than the bands below.

Domain: generations with at least one sign change per feature and at most N/20 (1 <= Z <= 409.6,
Kac-Rice), wave numbers 8 <= k <= pi N / 16. Printed:
 - with an input error, the largest measured fraction minus the ceiling of the target over all
   generations, windows, seeds, M, s and k (slack 1e-9);
 - single targets without and with input error (r = 0.01, 0.03), on the domain: settings outside the
   band |mean over seeds of (measured - predicted)| <= max(0.03, 3 s.e.), r.m.s. difference (band
   0.015), mean signed and largest difference, by M, s, eps and by ranges of Z;
 - generations with fewer than one sign change per feature;
 - choice of the block size without input error: for every (window, M, s, k) the generation with the
   largest predicted fraction among the generations 7..n_hi (n_hi the last one with Z <= N/20), and the
   loss of measured fraction against the best measured generation (band 0.02); the best measured and
   predicted generations per k, and the sign changes at the best generation against the wave number.

Run from code/ (after crossing_statistics.py; about 30 minutes with six worker processes):
    python fourier_targets.py    summary to standard output, saved as ../results/fourier_targets_log.txt
Output: ../results/fourier_targets.npz (meas, se: measured fractions (eps, generation, r, M, s, k);
pred; ceiling (r, k); Z (Kac-Rice), zgrid (counted on the grid); kdom, gdom; best: best measured and
predicted generation). A reduced configuration (generations 7..19, pool 4096, grid 2048 + 2 x 256,
seeds 0, 1, first seed entry 554) is run with: python fourier_targets.py dry <output folder>.
"""
import sys
import time
from multiprocessing import Pool
import numpy as np
import hsg

DRY = len(sys.argv) > 2 and sys.argv[1] == "dry"
OUT = sys.argv[2] if DRY else "../results"
T0, G0 = 0.3, 7
DEPTH, P, N, PAD = (19, 4096, 2048, 256) if DRY else (23, 32768, 8192, 1024)
BASE = 554 if DRY else 54
EPS = (0.1, 0.3)
EPS_INDEX_STATS = (1, 2)
SEEDS = (0, 1) if DRY else (0, 1, 2)
MS = (64, 256, 1024)
MMAX = 1024
S_VALUES = np.array([0.05, 0.2, 0.8])
RS = (0.01, 0.03)
NG = DEPTH - G0 + 1
WORKERS = 6
H = 2.0 / N
XG = -1.0 + (2.0 * np.arange(-PAD, N + PAD) + 1.0) / N
X = XG[PAD:PAD + N]
KS = np.geomspace(4.0, 1600.0, 18)
NK = len(KS)
Y = np.concatenate([np.cos(KS[None, :] * X[:, None]), np.sin(KS[None, :] * X[:, None])], axis=1)
Y = Y - Y.mean(axis=0)
VY = np.mean(Y ** 2, axis=0)
KERNEL = "../results/crossing_statistics.npz"


def fractions(c, Sig):
    """Explained fractions (M index, s, k) for cross-covariances c (features, targets) and covariance Sig."""
    out = np.zeros((len(MS), len(S_VALUES), NK))
    for iM, M in enumerate(MS):
        nb = MMAX // M
        for b in range(nb):
            sl = slice(b * M, (b + 1) * M)
            m, V = np.linalg.eigh(Sig[sl, sl])
            pr = (V.T @ c[sl]) ** 2
            for i_s, s in enumerate(S_VALUES):
                r2 = np.sum(pr / (np.maximum(m, 0.0)[:, None] + s * s), axis=0) / VY
                out[iM, i_s] += 0.5 * (r2[:NK] + r2[NK:]) / nb
    return out


def cap_task(args):
    ie, seed = args
    eps = EPS[ie]
    F = np.zeros((NG, N + 2 * PAD, MMAX), dtype=np.float16)

    def visit(g, i, K):
        if g >= G0:
            F[g - G0, i:i + K.shape[0]] = np.tanh(K[:, :MMAX])

    hsg.pool_columns([BASE, ie, P, seed], P, DEPTH, T0 * (1.0 + eps * XG), visit, max(1, 1_000_000 // P))
    out = np.zeros((NG, len(RS) + 1, len(MS), len(S_VALUES), NK))
    zgrid = np.zeros(NG)
    for ig in range(NG):
        nt = hsg.NoisyTemperature(F[ig], PAD)
        Fi = nt.Fg[PAD:PAD + N]
        zgrid[ig] = np.mean(np.sum(np.signbit(Fi[1:]) != np.signbit(Fi[:-1]), axis=0))
        Fi = Fi - Fi.mean(axis=0)
        out[ig, 0] = fractions(Fi.T @ Y / N, Fi.T @ Fi / N)
        for ir, r in enumerate(RS):
            g = hsg.noise_weights(r, H)
            Gp, _ = nt.moments(g)
            out[ig, ir + 1] = fractions(nt.smooth(g).T @ Y / N, Gp)
    return out, zgrid


def predict_task(args):
    ie, g = args                                                     # g: generation index (generation g + 1)
    A = np.load(KERNEL)
    xg, wg = A["xg"], A["wg"]; pK0 = A["pK0"].mean(axis=0); quant = A["quant"]; eps = EPS[ie]
    nu0 = (A["pK0"] * A["absa"]).mean(axis=0)[:, 3]; flip = A["flip"].mean(axis=0)
    gk = max(g, 13)                                                  # sign kernel of generation 14 for n < 14
    kern = (nu0[gk] * A["deltas"], 1.0 - 2.0 * flip[gk])
    i0 = 7 * EPS_INDEX_STATS[ie]
    nodes = [(wg[m], 0.5, pK0[g, i0 + m], quant[g, i0 + m] * eps / (1.0 + eps * xg[m])) for m in range(7)]
    sp = hsg.CrossingSpectrum(nodes, kernel=kern)
    out = np.zeros((len(MS), len(S_VALUES), NK))
    for iM, M in enumerate(MS):
        for i_s, s in enumerate(S_VALUES):
            k, fr = hsg.tone_capture(sp, M, s)
            out[iM, i_s] = np.interp(np.log(KS), np.log(k), fr)
    return out, sp.Z


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True, linewidth=220)
    tasks = [(ie, s) for ie in range(len(EPS)) for s in SEEDS]
    ptasks = [(ie, g) for ie in range(len(EPS)) for g in range(G0 - 1, DEPTH)]
    with Pool(WORKERS) as mp:
        res = dict(zip(tasks, mp.imap(cap_task, tasks, chunksize=1)))
        print(f"features and explained fractions done [{time.time() - t0:.0f} s]", flush=True)
        pres = dict(zip(ptasks, mp.imap(predict_task, ptasks, chunksize=2)))
    print(f"predictions done [{time.time() - t0:.0f} s]", flush=True)
    gens = np.arange(G0, DEPTH + 1)
    raw = np.array([[res[ie, s][0] for s in SEEDS] for ie in range(len(EPS))])       # (eps, seed, gen, r, M, s, k)
    meas = raw.mean(axis=1); se = raw.std(axis=1, ddof=1) / np.sqrt(len(SEEDS))       # (eps, gen, r, M, s, k)
    zgrid = np.array([[res[ie, s][1] for s in SEEDS] for ie in range(len(EPS))]).mean(axis=1)
    pred0 = np.array([[pres[ie, g][0] for g in range(G0 - 1, DEPTH)] for ie in range(len(EPS))])   # (eps, gen, M, s, k)
    Z = np.array([[pres[ie, g][1] for g in range(G0 - 1, DEPTH)] for ie in range(len(EPS))])
    ceil = np.array([0.5 * (c[:NK] + c[NK:]) for c in (hsg.target_ceiling(Y, r, N) for r in RS)])  # (r, k)
    pred = np.concatenate([pred0[:, :, None], pred0[:, :, None] * ceil[None, None, :, None, None, :]], axis=2)
    kdom = (KS >= 8.0) & (KS <= np.pi * N / 16.0)
    gdom = (Z >= 1.0) & (Z <= N / 20)                                # (eps, gen)
    ghi = Z <= N / 20
    agrees = {}
    print(f"T0 = {T0}, pool {P}, grid {N} + 2 x {PAD}, seeds {SEEDS}; wave numbers k: {np.round(KS, 1)}")
    print("oscillations across the input range, k / pi:", np.round(KS / np.pi, 1))
    for ir, r in enumerate(RS):
        print(f"ceiling of a tone for r = {r}: {np.round(ceil[ir], 4)};  exp(-r^2 k^2): {np.round(np.exp(-(r * KS) ** 2), 4)}")
    for ie, eps in enumerate(EPS):
        print(f"\n=== eps = {eps}, M = 256, s = 0.2, no input error: generation, Z (Kac-Rice), Z (grid) | measured (m) and predicted (p) fraction per k ===")
        for ig, n in enumerate(gens):
            print(f"{n:3d} {Z[ie, ig]:8.2f} {zgrid[ie, ig]:8.2f} m", meas[ie, ig, 0, 1, 1]); print("                      p", pred[ie, ig, 0, 1, 1])

    # ---- measured fractions against the ceiling of the target
    over = raw[:, :, :, 1:] - ceil[None, None, None, :, None, None, :] - 1e-9
    agrees["ceiling"] = bool(np.all(over <= 0.0))
    print(f"\nceiling of the target: largest measured fraction minus ceiling over {over.size} values: {over.max():+.2e};"
          f" largest measured / ceiling: {np.max(raw[:, :, :, 1:] / ceil[None, None, None, :, None, None, :]):.4f} ->", "all at or below the ceiling" if agrees["ceiling"] else "some above the ceiling")

    # ---- single targets
    d = meas - pred
    tol = np.maximum(0.03, 3.0 * se)
    dom = gdom[:, :, None, None, None, None] & kdom[None, None, None, None, None, :] & np.ones(d.shape, dtype=bool)
    for key, rsel, what in (("single targets, no input error", [0], "no input error"), ("single targets, input error", [1, 2], "input error r = 0.01, 0.03")):
        dm = dom[:, :, rsel]; dd = d[:, :, rsel]
        nbad = int((np.abs(dd)[dm] > tol[:, :, rsel][dm]).sum()); rms = float(np.sqrt(np.mean(dd[dm] ** 2)))
        agrees[key] = nbad == 0 and rms <= 0.015
        print(f"\nsingle targets, {what}: {int(dm.sum())} points in the domain; outside max(0.03, 3 s.e.): {nbad}; r.m.s. difference {rms:.4f}"
              f"; mean signed {dd[dm].mean():+.4f}; largest |difference| {np.abs(dd[dm]).max():.4f} ->", "all inside the band, r.m.s. <= 0.015" if agrees[key] else "not all inside the band or r.m.s. > 0.015")
        print("   largest |difference| by M:", [round(float(np.abs(dd[:, :, :, i][dm[:, :, :, i]]).max()), 4) for i in range(len(MS))],
              " by s:", [round(float(np.abs(dd[:, :, :, :, i][dm[:, :, :, :, i]]).max()), 4) for i in range(len(S_VALUES))],
              " by eps:", [round(float(np.abs(dd[i][dm[i]]).max()), 4) for i in range(len(EPS))])
        for lo, hi in ((1.0, 2.0), (2.0, 5.0), (5.0, 1e9)):
            band = dm & ((Z >= lo) & (Z < hi))[:, :, None, None, None, None]
            if band.any():
                print(f"   {lo:g} <= Z < {hi:g}: {int(band.sum())} points, r.m.s. {np.sqrt(np.mean(dd[band] ** 2)):.4f}, mean signed {dd[band].mean():+.4f},"
                      f" largest {np.abs(dd[band]).max():.4f}, outside {int((np.abs(dd)[band] > tol[:, :, rsel][band]).sum())}")
        if nbad:
            for idx in np.argwhere(dm & (np.abs(dd) > tol[:, :, rsel]))[:30]:
                ie, ig, jr, iM, i_s, ik = idx
                print(f"   outside: eps {EPS[ie]}, n {gens[ig]}, r index {rsel[jr]}, M {MS[iM]}, s {S_VALUES[i_s]}, k {KS[ik]:.1f}:"
                      f" measured {meas[ie, ig, rsel[jr], iM, i_s, ik]:.4f}, predicted {pred[ie, ig, rsel[jr], iM, i_s, ik]:.4f}, s.e. {se[ie, ig, rsel[jr], iM, i_s, ik]:.4f}")
    low = ((Z < 1.0)[:, :, None, None, None, None] & kdom[None, None, None, None, None, :] & np.ones(d.shape, dtype=bool))[:, :, :1]
    if low.any():
        print(f"\nfewer than one sign change per feature, no input error ({int(low.sum())} points): r.m.s. difference"
              f" {np.sqrt(np.mean(d[:, :, :1][low] ** 2)):.4f}, mean signed {d[:, :, :1][low].mean():+.4f}, largest {np.abs(d[:, :, :1][low]).max():.4f}")

    # ---- choice of the block size
    worst, ncase, nbad3, shift = 0.0, 0, 0, []
    best_tab = np.zeros((len(EPS), len(MS), len(S_VALUES), NK, 2), dtype=int)
    for ie in range(len(EPS)):
        gi = np.flatnonzero(ghi[ie])
        for iM in range(len(MS)):
            for i_s in range(len(S_VALUES)):
                for ik in np.flatnonzero(kdom):
                    mm, pp = meas[ie, gi, 0, iM, i_s, ik], pred[ie, gi, 0, iM, i_s, ik]
                    loss = float(mm.max() - mm[int(np.argmax(pp))])
                    best_tab[ie, iM, i_s, ik] = gens[gi[int(np.argmax(mm))]], gens[gi[int(np.argmax(pp))]]
                    shift.append(int(np.argmax(mm)) - int(np.argmax(pp)))
                    worst = max(worst, loss); ncase += 1; nbad3 += loss > 0.02
    agrees["choice of the block size"] = nbad3 == 0
    shift = np.array(shift)
    print(f"\nchoice of the block size: {ncase} cases; loss of explained fraction when the generation is chosen from the prediction: largest {worst:.4f};"
          f" cases with a loss above 0.02: {nbad3} ->", "all losses <= 0.02" if agrees["choice of the block size"] else "some losses above 0.02")
    print(f"   best measured generation minus best predicted generation: {dict(zip(*np.unique(shift, return_counts=True)))}")
    for ie, eps in enumerate(EPS):
        print(f"   eps = {eps}, M = 256: best generation measured/predicted per k (columns k = {np.round(KS[kdom], 0)})")
        for i_s, s in enumerate(S_VALUES):
            print(f"      s = {s}: " + " ".join(f"{a}/{b}" for a, b in best_tab[ie, 1, i_s, kdom]))
        i_s = 1
        zb = [Z[ie, best_tab[ie, 1, i_s, ik, 0] - G0] for ik in np.flatnonzero(kdom)]
        print(f"      sign changes per feature at the best measured generation (s = 0.2), divided by the oscillations k / pi: "
              + " ".join(f"{z / (k / np.pi):.2f}" for z, k in zip(zb, KS[kdom])))
    print("\ninside the bands:", " | ".join(f"{k}: {'yes' if v else 'no'}" for k, v in agrees.items()))
    np.savez_compressed(f"{OUT}/fourier_targets.npz", eps=np.array(EPS), gens=gens, Ms=np.array(MS), s_values=S_VALUES, rs=np.array(RS), ks=KS, N=N,
                        meas=meas, se=se, pred=pred, ceiling=ceil, Z=Z, zgrid=zgrid, kdom=kdom, gdom=gdom, best=best_tab)
    print(f"total time {time.time() - t0:.0f} s")
