"""Kernel baseline: a capacity prediction that uses no step model.

The crossing prediction obtains the mean capacity from the density of the couplings at zero, their
slopes there and the sign kernel. The baseline computed here measures the disorder-averaged centred
feature kernel directly and applies the same random-matrix step to it, with nothing else; it shows
how much of the accuracy of the crossing prediction needs the step picture.

Baseline.
 Kernel pool: one pool of P = 131072 couplings per temperature window (seeds [201, ir, ie, P, 0]; the
   measurement pools of capacity_comparison.py have seeds [91, ...], the calibration pools of the
   crossing prediction [21, ...]); the features of its first P_B = 4096 members on the grid of N = 8192
   inputs at every generation of the domain of the main comparison.
   Centred over the grid: G_B = F_c^T F_c / N (P_B x P_B). Its eigenvalues divided by P_B are the sample
   spectrum q_k of the kernel operator; C_B(a) = sum_k q_k / (q_k + a). t_i = v_i / <v>, v_i the variance of
   feature i over the grid (the diagonal of G_B): the measured distribution of feature variances.
 Deterministic equivalent for n features that differ only by their variance (Q_i = t_i Q; the general
   equivalent of the paper with this choice; the count rule of the Supplemental Material with the
   measured t in place of j / Z):
        C_n(a) = df(a / g_n),   g_n = < t / (1 + t C_n / (n g_n)) >,   df(lam) = sum q / (q + lam) (population).
   Used twice with the same population spectrum: for the P_B kernel members (which removes the finite-sample
   distortion of q_k) and for the M features at a = s^2 / M. Eliminating df:
        C = C_B( (s^2 / M) g_B(C) / g_M(C) ),
   g_n(C) from  < t th / (1 + t th) > = C / n,  g_n = C / (n th).   One root in 0 < C < M (bisection).
   "variance-resolved": t as measured.  "standard": t = 1 for every feature, g_n = 1 - C / n (the
   standard deterministic equivalent).
 No zero density, no slopes, no sign kernel, no Kac-Rice rate, no step spectrum enters. Nothing is fitted.
 Per window the prediction rests on one kernel pool; pools of 32768 scatter collectively by about 1.2 % in
 capacity, so a pool four times larger is used (expected scatter about 0.6 %).

Compared with the stored measurements of capacity_comparison.py (../results/capacity_comparison.npz:
mean over six pools at T0 = 0.3 and three at T0 = 0.5, P = 32768, first 1024 members, N = 8192; arrays
meas_*, se_*), on the stored domain of the main comparison (dom_printed_*: Kbar_n >= 10,
1 <= Z <= N/20, measured C >= 10), all eps, M, s. The stored crossing prediction (printed_*) is
evaluated on the same points for reference.

Printed, per temperature, with the band of agreement max(6 % of C_meas, 2 s.e., 0.5): for the
variance-resolved baseline, the number of settings outside the band and the r.m.s. relative deviation,
and whether every setting lies inside the band with r.m.s. <= 4 % and whether r.m.s. <= 1.5 % (the
threshold allows for the scatter of the single kernel pool per window, about 0.6 %, in addition to the
deviation of the crossing prediction); for the standard equivalent, whether at least one setting lies
outside the band (whether the unequal variances of the features are needed). Further: the crossing
prediction on the same points; both baselines below and above 0.8 M / (1 + s^2); mean signed deviation
per window (a common offset of a window is the mark of the kernel pool's own scatter); r.m.s. by M and
by s; the settings outside the band.

Writes ../results/kernel_prediction.npz (variance_*, standard_*, and per window the generations,
spectra q and relative variances t). Run from this folder:
    python kernel_prediction.py | tee ../results/kernel_prediction_log.txt
About 75 minutes with 3 worker processes.
Reduced run (other seeds [1201, ...], pool 8192, 512 kernel members, every 8th input of the grid, two
generations per window, output to the given folder):
    python kernel_prediction.py dry <output folder>
"""
import sys
import time
from multiprocessing import Pool
import numpy as np
import hsg

RES = "../results"
N, P, PB = 8192, 131072, 4096
T0S = (0.3, 0.5)
WORKERS = 3
DRY = len(sys.argv) > 2 and sys.argv[1] == "dry"
LABEL, OUT = (1201, sys.argv[2]) if DRY else (201, RES)
STRIDE = 8 if DRY else 1
if DRY:
    P, PB = 8192, 512
STORED = np.load(f"{RES}/capacity_comparison.npz")
EPS, MS, SV = STORED["eps"], STORED["Ms"], STORED["s_values"]
TAGS = [f"T{t:g}" for t in T0S]


def generations(ir, ie):
    """Generations (1-based) of window ie that have a point in the stored domain of the main comparison."""
    g = np.flatnonzero(STORED[f"dom_printed_{TAGS[ir]}"][ie].any(axis=(1, 2))) + 1
    return (g[:1].tolist() + g[-1:].tolist()) if DRY else g.tolist()


def kernel_task(args):
    """Sample spectrum q_k (descending) and relative variances t_i of the kernel pool of one window."""
    ir, ie = args
    gens = generations(ir, ie)
    x = (-1.0 + (2.0 * np.arange(N) + 1.0) / N)[::STRIDE]
    S = {g: np.zeros((PB, PB)) for g in gens}
    m1 = {g: np.zeros(PB) for g in gens}

    def visit(g, i, K):
        if g in S:
            f = np.tanh(K[:, :PB])
            S[g] += f.T @ f
            m1[g] += f.sum(axis=0)

    hsg.pool_columns([LABEL, ir, ie, P, 0], P, max(gens), T0S[ir] * (1.0 + EPS[ie] * x), visit, 16)
    q = np.zeros((len(gens), PB)); t = np.zeros((len(gens), PB))
    for k, g in enumerate(gens):
        cov = S[g] / len(x) - np.outer(m1[g] / len(x), m1[g] / len(x))
        v = np.diag(cov).copy()
        q[k] = np.maximum(np.linalg.eigvalsh(cov), 0.0)[::-1] / PB
        t[k] = v / v.mean()
        S[g] = None
    return gens, q, t


def g_of(C, n, t):
    """g_n(C) of the header: < t th / (1 + t th) > = C / n, g = C / (n th). t = None: the standard form."""
    if t is None:
        return 1.0 - C / n
    target = C / n
    lo, hi = 0.0, 1.0
    while np.mean(t * hi / (1.0 + t * hi)) < target:
        hi *= 2.0
        if hi > 1e18:
            return 0.0                                        # C / n at the share of features with t > 0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.mean(t * mid / (1.0 + t * mid)) < target:
            lo = mid
        else:
            hi = mid
    return target / (0.5 * (lo + hi))


def predict(q, t, M, s):
    """Root of C = C_B((s^2 / M) g_B(C) / g_M(C)) in 0 < C < M."""
    a = s * s / M
    top = min(M, np.count_nonzero(q > 0)) * (1.0 - 1e-12)

    def resid(C):
        gm = g_of(C, M, t)
        if gm <= 0.0:
            return -1.0
        return float(np.sum(q / (q + a * g_of(C, PB, t) / gm))) - C

    lo, hi = 0.0, top
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if resid(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def predict_task(args):
    q, t = args
    out = np.zeros((2, len(MS), len(SV)))
    for iM, M in enumerate(MS):
        for i_s, s in enumerate(SV):
            out[0, iM, i_s] = predict(q, t, int(M), float(s))
            out[1, iM, i_s] = predict(q, None, int(M), float(s))
    return out


def judge(name, meas, se, pred, dom, flags=None, key=None, rms_max=0.04, want_fail=False):
    n = int(dom.sum())
    dev = meas - pred; tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5); rel = dev / meas
    nbad = int((np.abs(dev)[dom] > tol[dom]).sum()); rms = float(np.sqrt(np.mean(rel[dom] ** 2)))
    line = (f"{name}: {n} points; outside the band: {nbad}; r.m.s. relative deviation {rms:.4f}; mean signed"
            f" (measured - predicted) {np.mean(rel[dom]):+.4f}; largest |relative deviation| {np.max(np.abs(rel[dom])):.4f}")
    if flags is not None:
        ok = (nbad > 0) if want_fail else (nbad == 0 and rms <= rms_max) if key.startswith("variance-resolved in band") else (rms <= rms_max)
        flags[key] = bool(ok); line += "; " + ("condition met" if ok else "condition not met")
    print(line)
    return nbad, rms


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    tasks = [(ir, ie) for ir in range(len(T0S)) for ie in range(len(EPS))]
    print(f"kernel pools: P = {P}, first {PB} members, grid {N // STRIDE}, seeds [{LABEL}, ir, ie, P, 0];"
          f" generations per window: " + "; ".join(f"T0={T0S[ir]} eps={EPS[ie]}: {generations(ir, ie)[0]}..{generations(ir, ie)[-1]}" for ir, ie in tasks), flush=True)
    with Pool(WORKERS) as mp:
        kern = dict(zip(tasks, mp.imap(kernel_task, tasks, chunksize=1)))
        print(f"kernels done [{time.time() - t0:.0f} s]", flush=True)
        jobs = [(ir, ie, k) for ir, ie in tasks for k in range(len(kern[ir, ie][0]))]
        preds = dict(zip(jobs, mp.imap(predict_task, [(kern[ir, ie][1][k], kern[ir, ie][2][k]) for ir, ie, k in jobs], chunksize=2)))
    print(f"predictions done [{time.time() - t0:.0f} s]", flush=True)

    flags, out = {}, {}
    for ir, tag in enumerate(TAGS):
        meas, se, dom, crossing = (STORED[f"{k}_{tag}"] for k in ("meas", "se", "dom_printed", "printed"))
        var = np.full(meas.shape, np.nan); std = np.full(meas.shape, np.nan)
        for ie in range(len(EPS)):
            for k, g in enumerate(kern[ir, ie][0]):
                var[ie, g - 1], std[ie, g - 1] = preds[ir, ie, k]
        if DRY:
            dom = dom & np.isfinite(var)
        assert np.all(np.isfinite(var[dom])) and np.all(np.isfinite(std[dom]))
        print(f"\n=== T0 = {T0S[ir]}: domain of the main comparison ({int(dom.sum())} points) ===")
        ab = "ab"[ir]
        judge(f"kernel baseline, variance-resolved (condition: every setting in the band, r.m.s. <= 4 %)", meas, se, var, dom, flags, f"variance-resolved in band T0={T0S[ir]}")
        judge(f"the same (condition: r.m.s. <= 1.5 %)", meas, se, var, dom, flags, f"variance-resolved r.m.s. <= 1.5 % T0={T0S[ir]}", rms_max=0.015)
        nb, _ = judge(f"kernel baseline, standard equivalent", meas, se, std, dom)
        flags[f"standard{ab}"] = nb > 0
        print("further comparisons:")
        judge("   crossing prediction (stored) on the same points", meas, se, crossing, dom)
        near = meas >= 0.8 * (MS[:, None] / (1.0 + SV[None, :] ** 2))[None, None]
        for lab, m in (("below 0.8 M/(1+s^2)", dom & ~near), ("at or above 0.8 M/(1+s^2)", dom & near)):
            if m.any():
                for nm, pr in (("variance-resolved", var), ("standard", std), ("crossing prediction", crossing)):
                    judge(f"   {lab}, {nm}", meas, se, pr, m)
        for ie, eps in enumerate(EPS):
            m = dom[ie]
            if m.any():
                r = lambda p: (meas[ie] - p[ie])[m] / meas[ie][m]
                print(f"   eps = {eps}: {int(m.sum())} points; mean signed deviation (measured - predicted), per cent:"
                      f" variance-resolved {100 * r(var).mean():+.2f}, standard {100 * r(std).mean():+.2f}, crossing prediction {100 * r(crossing).mean():+.2f};"
                      f" r.m.s.: {100 * np.sqrt(np.mean(r(var) ** 2)):.2f}, {100 * np.sqrt(np.mean(r(std) ** 2)):.2f}, {100 * np.sqrt(np.mean(r(crossing) ** 2)):.2f}")
        rel = (meas - var) / meas
        print("   variance-resolved, r.m.s. relative deviation by s:",
              [round(float(np.sqrt(np.mean(rel[:, :, :, i][dom[:, :, :, i]] ** 2))), 4) if dom[:, :, :, i].any() else None for i in range(len(SV))],
              " by M:", [round(float(np.sqrt(np.mean(rel[:, :, i][dom[:, :, i]] ** 2))), 4) if dom[:, :, i].any() else None for i in range(len(MS))])
        tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5)
        for nm, pr in (("variance-resolved", var), ("standard", std)):
            bad = np.argwhere(dom & (np.abs(meas - pr) > tol))
            for ie, g, iM, i_s in bad[:12]:
                print(f"   outside ({nm}): eps {EPS[ie]}, n {g + 1}, M {MS[iM]}, s {SV[i_s]}: measured {meas[ie, g, iM, i_s]:.2f} ± {se[ie, g, iM, i_s]:.2f},"
                      f" predicted {pr[ie, g, iM, i_s]:.2f}")
            if len(bad) > 12:
                print(f"   ... and {len(bad) - 12} more ({nm})")
        out.update({f"variance_{tag}": var, f"standard_{tag}": std})
        for ie in range(len(EPS)):
            out[f"gens_{tag}_{ie}"] = np.array(kern[ir, ie][0]); out[f"q_{tag}_{ie}"] = kern[ir, ie][1]; out[f"t_{tag}_{ie}"] = kern[ir, ie][2]

    flags["standard equivalent: settings outside the band at both temperatures"] = flags.pop("standarda") and flags.pop("standardb")
    print("\nsummary:", " | ".join(f"{k}: {'yes' if v else 'no'}" for k, v in flags.items()))
    print("baseline without a step model with the accuracy of the crossing prediction (variance-resolved, both conditions at both temperatures):",
          "yes" if all(flags[k] for k in ("variance-resolved in band T0=0.3", "variance-resolved in band T0=0.5", "variance-resolved r.m.s. <= 1.5 % T0=0.3", "variance-resolved r.m.s. <= 1.5 % T0=0.5")) else "no",
          "| standard equivalent outside the band with the measured kernel (unequal variances needed):", "yes" if flags["standard equivalent: settings outside the band at both temperatures"] else "no")
    np.savez_compressed(OUT + "/kernel_prediction.npz", eps=EPS, Ms=MS, s_values=SV, N=N, P=P, PB=PB, **out)
    print(f"total time {time.time() - t0:.0f} s")
