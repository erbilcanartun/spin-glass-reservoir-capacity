"""Capacity when the temperature that carries the input is set with an error, and the channel ceiling.

Setting. T = T0 (1 + eps x + sigma eta), x uniform on [-1, 1], eta ~ N(0, 1) drawn afresh at every
presentation, so that the features see x' = x + r eta with r = sigma / eps. Two kinds of error:
  common:      one eta for all features (one thermostat for the whole set of blocks);
  independent: one eta per feature (each block has its own temperature error).
Features f_i = tanh K_i^(n)(T) of the pool, read with additive read-out noise s. Targets are zero-mean
functions y(x) of the intended input; the read-out is linear.

Measured (population values for the discretised error; eta is not sampled):
  pool P = 32768, T0 = 0.3, grid of N = 8192 inputs extended by 2048 points on each side (the error
  moves the input along the same grid; Gaussian weights truncated at 5 r), generations 7..24,
  eps = 0.1 and 0.3, three pools per window with seeds [33, window, P, seed], M = 64, 256, 1024 from
  the first 1024 members, s = 0.05 .. 0.8, r = 0.003, 0.01, 0.03, 0.1 (sigma = r eps from 3e-4 to 3e-2).
  With B the covariance over x of the error-averaged features E[f(x') | x] and Gp the covariance of
  f(x') over x and eta:   C = tr[(Sigma + s^2)^-1 B],
  Sigma = Gp (common),  Sigma = B + diag(Gp - B) (independent)   (hsg.noise_capacity_blocks).
  Features are stored as float16 (rounding error below 2.5e-4, variance 1e-7 against s^2 >= 2.5e-3).

Predicted from ../results/crossing_statistics.npz (density of K at zero, slopes at zero and the sign
kernel S(tau), measured on separate pools with other seeds; nothing is fitted):
  ceiling     C_max(r) = chi-square information of the pair (x, x') = hsg.precision_bound(r);
              holds for common error, any features, any M, any s.  C_max = 1/(r sqrt(pi)) - 0.31 for r << 1.
  common      C = capture * C_max(r), capture = int dx int dk exp(-r^2 k^2) w0/(w0 + s^2/M) / int dx int dk exp(-r^2 k^2),
              w0 the effective spectrum of the error-free features (step-resolved spectrum of hsg.CrossingSpectrum);
  independent the step-resolved capacity with every step smoothed, P_a(k) exp(-r^2 k^2), and the power
              removed counted as additional noise of that feature (hsg.capacity_temperature_noise).
  In both, the low-wave-number factor of the spectrum is taken from the measured sign kernel of the same
  generation (generation 14 for n < 14); the Poisson form exp(-2 tau) is evaluated for comparison.

Scope of the predictions:
 (1) The measured sign kernel has less power at small wave numbers than the Poisson form (sign changes
     more regular than Poisson); with the Poisson form the prediction is too high at the deepest
     generations. The leading-order integral for common error exceeds the exact ceiling by the constant
     0.31 on the plateau; the capture fraction is therefore multiplied by the exact ceiling.
 (2) The error-free formula omits an additive term of order 0.5, visible where a feature has fewer than
     one sign change, with and without input error. The reduction by the error is therefore compared as
     C_meas(r) against C_meas(0) C_pred(r) / C_pred(0), per pool; the absolute comparison is printed too.
 (3) The formulas are derived for r << 1. The input x' extends beyond the window and its density is lower
     near the two ends, an effect of relative size about 0.56 r (an estimate) that they omit. The
     comparisons of the reduction and of the half-maximum generations are therefore restricted to
     r <= 0.03; r = 0.1 enters the ceiling, which is exact for every r, and is printed separately.

Printed:
 - a check of the capacity formula with input error: one feature set (eps = 0.1, seed 0, generation 14,
   first 256 features, s = 0.2, r = 0.01), Legendre targets of degree 2, 10, 30, 80, both kinds of error;
   explained fraction from the formula against a direct simulation (200000 training and 200000 test
   presentations with sampled temperature and read-out noise, least squares);
 - measured and predicted capacities by generation;
 - the ceiling: every measured common-error capacity against C_max(r), and the largest capacity over the
   generations at M = 1024, s = 0.05 in units of C_max(r);
 - the reduction by common and by independent errors on the domain r <= 0.03, generations 7..24 with
   Z <= N/20 (Kac-Rice), measured C(r) >= 5 and C(r) <= 0.9 C(0), all eps, M, s: RMS relative deviation
   and the settings outside the band max(6 % of C, 2 s.e., 0.5), with the alternatives for comparison;
 - half-maximum generations: for each (kind, eps, M, s, r) the generations n_rise and n_fall at which the
   curve over generations 7..n_hi (n_hi the last generation with Z <= N/20) crosses half of its own
   maximum before and after the maximum (linear interpolation of log2 C in n), measured against
   predicted for the predicted crossings in [8, n_hi - 1].
Arrays: ../results/input_error.npz.

Run from code/ after crossing_statistics.py (about 15 minutes with six worker processes):
    python input_error.py | tee ../results/input_error_log.txt
"""
import time
from multiprocessing import Pool
import numpy as np
import hsg

T0, DEPTH, P, N, PAD = 0.3, 24, 32768, 8192, 2048
EPS = (0.1, 0.3)
EPS_INDEX_STATS = (1, 2)                    # position of these windows in crossing_statistics.npz
SEEDS = (0, 1, 2)
MS = (64, 256, 1024)
MMAX = 1024
S_VALUES = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
RS = (0.003, 0.01, 0.03, 0.1)
G0 = 7                                      # first stored generation (s_n >= 10 from here at T0 = 0.3)
NG = DEPTH - G0 + 1
WORKERS = 6
H = 2.0 / N
XG = -1.0 + (2.0 * np.arange(-PAD, N + PAD) + 1.0) / N
KERNEL = "../results/crossing_statistics.npz"
CHECK = dict(gen=14, M=256, s=0.2, r=0.01, degrees=(2, 10, 30, 80), ntr=200_000, nte=200_000)


def direct_check(Fgen):
    """Explained fraction of four targets, formula against simulation, for both kinds of error."""
    c = CHECK
    M, s, r = c["M"], c["s"], c["r"]
    F = np.asarray(Fgen[:, :M], dtype=float)
    g = hsg.noise_weights(r, H); L = (len(g) - 1) // 2
    x = XG[PAD:PAD + N]
    Y = hsg.legendre_targets(x, max(c["degrees"]))[:, [d - 1 for d in c["degrees"]]]
    Y = Y - Y.mean(axis=0)
    nt = hsg.NoisyTemperature(F, PAD)
    Gp, B = nt.moments(g)
    Fs = nt.smooth(g); Fs = Fs - Fs.mean(axis=0)
    cvec = Fs.T @ Y / N                                              # (M, targets)
    vy = np.mean(Y ** 2, axis=0)
    formula = []
    for Sig in (Gp, B + np.diag(np.diag(Gp) - np.diag(B))):
        formula.append(np.einsum("it,it->t", cvec, np.linalg.solve(Sig + s * s * np.eye(M), cvec)) / vy)
    rng = np.random.default_rng([33, 999])
    cols = np.arange(M)

    def batch(nb, common):
        a = rng.integers(0, N, size=nb)
        if common:
            j = rng.choice(len(g), size=nb, p=g) - L
            f = F[PAD + a + j]
        else:
            j = rng.choice(len(g), size=(nb, M), p=g) - L
            f = F[PAD + a[:, None] + j, cols[None, :]]
        return np.concatenate([f + s * rng.standard_normal((nb, M)), np.ones((nb, 1))], axis=1), Y[a]

    simulated = []
    for common in (True, False):
        A = np.zeros((M + 1, M + 1)); b = np.zeros((M + 1, Y.shape[1]))
        for _ in range(c["ntr"] // 20_000):
            X, y = batch(20_000, common)
            A += X.T @ X; b += X.T @ y
        W = np.linalg.solve(A, b)
        err = np.zeros(Y.shape[1]); var = np.zeros(Y.shape[1]); cnt = 0
        for _ in range(c["nte"] // 20_000):
            X, y = batch(20_000, common)
            err += np.sum((y - X @ W) ** 2, axis=0); var += np.sum(y ** 2, axis=0); cnt += len(y)
        simulated.append(1.0 - err / var)
    return np.array(formula), np.array(simulated)


def cap_task(args):
    ie, seed = args
    eps = EPS[ie]
    F = np.zeros((NG, N + 2 * PAD, MMAX), dtype=np.float16)

    def visit(g, i, K):
        if g >= G0:
            F[g - G0, i:i + K.shape[0]] = np.tanh(K[:, :MMAX])

    hsg.pool_columns([33, ie, P, seed], P, DEPTH, T0 * (1.0 + eps * XG), visit, max(1, 1_000_000 // P))
    caps = np.zeros((NG, len(RS) + 1, 2, len(MS), len(S_VALUES)))    # r index 0 = no temperature noise
    zgrid = np.zeros(NG)
    check = None
    for ig in range(NG):
        nt = hsg.NoisyTemperature(F[ig], PAD)
        Fi = nt.Fg[PAD:PAD + N]
        zgrid[ig] = np.mean(np.sum(np.signbit(Fi[1:]) != np.signbit(Fi[:-1]), axis=0))
        Fi = Fi - Fi.mean(axis=0)
        S = Fi.T @ Fi / N
        caps[ig, 0, 0], caps[ig, 0, 1] = hsg.noise_capacity_blocks(S, S, MS, S_VALUES)
        for ir, r in enumerate(RS):
            Gp, B = nt.moments(hsg.noise_weights(r, H))
            caps[ig, ir + 1, 0], caps[ig, ir + 1, 1] = hsg.noise_capacity_blocks(Gp, B, MS, S_VALUES)
        if ie == 0 and seed == 0 and ig + G0 == CHECK["gen"]:
            check = direct_check(F[ig])
    return caps, zgrid, check


def predict_task(args):
    ie, g = args                                                     # g: generation index (generation g + 1)
    A = np.load(KERNEL)
    xg, wg = A["xg"], A["wg"]; pK0 = A["pK0"].mean(axis=0); quant = A["quant"]; eps = EPS[ie]
    nu0 = (A["pK0"] * A["absa"]).mean(axis=0)[:, 3]; flip = A["flip"].mean(axis=0)
    gk = max(g, 13)                                                  # sign kernel of generation 14 for n < 14
    kern = (nu0[gk] * A["deltas"], 1.0 - 2.0 * flip[gk])
    i0 = 7 * EPS_INDEX_STATS[ie]
    nodes = [(wg[m], 0.5, pK0[g, i0 + m], quant[g, i0 + m] * eps / (1.0 + eps * xg[m])) for m in range(7)]
    out = np.zeros((2, len(RS) + 1, 3, len(MS), len(S_VALUES)))      # (kernel | Poisson, r, (common leading, independent, capture))
    sp = None
    for iv, sp in enumerate((hsg.CrossingSpectrum(nodes, kernel=kern), hsg.CrossingSpectrum(nodes))):
        for iM, M in enumerate(MS):
            for i_s, s in enumerate(S_VALUES):
                out[iv, 0, :2, iM, i_s] = hsg.capacity_temperature_noise(sp, M, s, 1e-9)[0]
                for ir, r in enumerate(RS):
                    out[iv, ir + 1, :, iM, i_s] = hsg.capacity_temperature_noise(sp, M, s, r)
    return out, sp.Z


def mean_se(a):
    a = np.asarray(a, dtype=float)
    return a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])


def half_max_crossings(curve):
    """Generations (index units) where `curve` crosses half of its maximum before and after the maximum;
    linear interpolation of log2 C. None where the curve does not start or end below the half level."""
    lc = np.log2(np.maximum(curve, 1e-300))
    im = int(np.argmax(lc)); half = lc[im] - 1.0
    rise = fall = None
    if lc[0] < half:
        i = int(np.flatnonzero(lc[:im + 1] >= half)[0])
        rise = i - 1 + (half - lc[i - 1]) / (lc[i] - lc[i - 1])
    if lc[-1] < half:
        i = im + int(np.flatnonzero(lc[im:] < half)[0])
        fall = i - 1 + (lc[i - 1] - half) / (lc[i - 1] - lc[i])
    return rise, fall


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    tasks = [(ie, s) for ie in range(len(EPS)) for s in SEEDS]
    ptasks = [(ie, g) for ie in range(len(EPS)) for g in range(G0 - 1, DEPTH)]
    with Pool(WORKERS) as mp:
        res = dict(zip(tasks, mp.imap(cap_task, tasks, chunksize=1)))
        print(f"features and capacities done [{time.time() - t0:.0f} s]", flush=True)
        pres = dict(zip(ptasks, mp.imap(predict_task, ptasks, chunksize=2)))
    print(f"predictions done [{time.time() - t0:.0f} s]", flush=True)

    gens = np.arange(G0, DEPTH + 1)
    bound = np.array([hsg.precision_bound(r, N) for r in RS])
    raw = np.array([[res[ie, s][0] for s in SEEDS] for ie in range(len(EPS))])       # (eps, seed, gen, r, type, M, s)
    meas, se = mean_se(np.swapaxes(raw, 0, 1))                                        # (eps, gen, r, type, M, s)
    zgrid = np.array([[res[ie, s][1] for s in SEEDS] for ie in range(len(EPS))]).mean(axis=1)
    pr = np.array([[pres[ie, g][0] for g in range(G0 - 1, DEPTH)] for ie in range(len(EPS))])  # (eps, gen, variant, r, 3, M, s)
    Z = np.array([[pres[ie, g][1] for g in range(G0 - 1, DEPTH)] for ie in range(len(EPS))])

    def assemble(iv, normalised):
        p = np.zeros_like(meas)
        p[:, :, :, 0] = pr[:, :, iv, :, 0]; p[:, :, :, 1] = pr[:, :, iv, :, 1]
        if normalised:
            p[:, :, 1:, 0] = pr[:, :, iv, 1:, 2] * bound[None, None, :, None, None]
        return p
    pred = assemble(0, True)                                         # the prediction
    alt = {"Poisson form": assemble(1, True), "leading order without the bound": assemble(0, False)}
    agrees = {}
    print(f"T0 = {T0}, pool {P}, grid {N} + 2 x {PAD}, seeds {SEEDS}; C_max(r) for r = {RS}: {np.round(bound, 3)};"
          f" 1/(r sqrt(pi)): {np.round(1.0 / (np.array(RS) * np.sqrt(np.pi)), 3)}")

    # ---- formula against a direct simulation
    formula, simulated = res[0, 0][2]
    d = np.abs(formula - simulated)
    agrees["simulation"] = bool(np.all(d <= 0.01))
    print(f"\nformula against direct simulation (generation {CHECK['gen']}, M = {CHECK['M']}, s = {CHECK['s']}, r = {CHECK['r']}, degrees {CHECK['degrees']}):")
    for it, name in enumerate(("common", "independent")):
        print(f"   {name:12s} formula {np.round(formula[it], 4)}  simulated {np.round(simulated[it], 4)}")
    print(f"   largest |difference| {d.max():.4f}; within 0.01:", "yes" if agrees["simulation"] else "no")

    # ---- tables
    for ie, eps in enumerate(EPS):
        for it, name in enumerate(("common", "independent")):
            print(f"\n=== eps = {eps}, {name} noise, s = 0.2: generation, Z (Kac-Rice), Z (grid) | for M = 64, 256, 1024 and"
                  f" r = 0, {RS}: measured/predicted ===")
            for ig, n in enumerate(gens):
                row = f"{n:3d} {Z[ie, ig]:8.2f} {zgrid[ie, ig]:8.2f} |"
                for iM in range(len(MS)):
                    for ir in range(len(RS) + 1):
                        row += f" {meas[ie, ig, ir, it, iM, 2]:6.1f}/{pred[ie, ig, ir, it, iM, 2]:6.1f}"
                    row += " |"
                print(row)

    # ---- channel ceiling
    over = raw[:, :, :, 1:, 0] - bound[None, None, None, :, None, None] * (1.0 + 1e-9)
    t1a = bool(np.all(over <= 0.0))
    print(f"\nceiling: largest measured common-error capacity minus C_max(r), over all {over.size} values: {over.max():+.4f} ->",
          "no capacity above the ceiling" if t1a else "capacity above the ceiling")
    t1b = True
    for ie, eps in enumerate(EPS):
        top = meas[ie, :, 1:, 0, 2, 0].max(axis=0)                   # M = 1024, s = 0.05: (r,)
        at = gens[meas[ie, :, 1:, 0, 2, 0].argmax(axis=0)]
        print(f"   eps = {eps}, M = 1024, s = 0.05: largest capacity over generations / C_max(r):", np.round(top / bound, 4), "at generation", at)
        t1b = t1b and bool(np.all((top / bound)[1:] >= 0.95))
    print("   largest capacity at least 0.95 C_max(r) for r = 0.01, 0.03, 0.1:", "yes" if t1b else "no")
    agrees["ceiling"] = t1a and t1b

    # ---- reduction by common and by independent errors
    inwin = (Z <= N / 20)[:, :, None, None, None]                    # (eps, gen, 1, 1, 1)
    RFORM = [i for i, r in enumerate(RS) if r <= 0.03]               # r values of the formula comparisons
    dom = {}
    for it, (key, name) in enumerate((("common error", "common"), ("independent errors", "independent"))):
        m_, p_ = meas[:, :, 1:, it], pred[:, :, 1:, it]              # (eps, gen, r, M, s)
        m0_ = meas[:, :, :1, it]
        rho = p_ / pred[:, :, :1, it]                                # predicted reduction factor
        dseed = raw[:, :, :, 1:, it] - rho[:, None] * raw[:, :, :, :1, it]        # (eps, seed, gen, r, M, s)
        dev, dse = mean_se(np.swapaxes(dseed, 0, 1))
        small_r = np.zeros(len(RS), dtype=bool); small_r[RFORM] = True
        base = inwin & (m_ >= 5.0) & (m_ <= 0.9 * m0_)
        dm = base & small_r[None, None, :, None, None]
        dom[name] = dm
        tol = np.maximum(np.maximum(0.06 * m_, 2 * dse), 0.5); rel = dev / m_
        nbad = int((np.abs(dev)[dm] > tol[dm]).sum()); rms = float(np.sqrt(np.mean(rel[dm] ** 2)))
        agrees[key] = nbad == 0 and rms <= 0.04
        print(f"\nreduction by {name} error (r <= 0.03): {int(dm.sum())} settings in the domain; outside the band: {nbad}; r.m.s. relative"
              f" deviation {rms:.4f}; mean signed {np.mean(rel[dm]):+.4f}; largest |relative deviation| {np.max(np.abs(rel[dm])):.4f} ->",
              "all inside the band, r.m.s. <= 4 %" if agrees[key] else "not all inside the band or r.m.s. > 4 %")
        print("   r.m.s. by r:", [round(float(np.sqrt(np.mean(rel[:, :, i][dm[:, :, i]] ** 2))), 4) for i in RFORM],
              " by M:", [round(float(np.sqrt(np.mean(rel[:, :, :, i][dm[:, :, :, i]] ** 2))), 4) for i in range(len(MS))],
              " by s:", [round(float(np.sqrt(np.mean(rel[..., i][dm[..., i]] ** 2))), 4) for i in range(len(S_VALUES))],
              " by eps:", [round(float(np.sqrt(np.mean(rel[i][dm[i]] ** 2))), 4) for i in range(len(EPS))])
        print("   by size of the reduction C(r)/C(0): " + "; ".join(
            f"{lo:.1f}-{hi:.1f}: {int(sel.sum())} settings, r.m.s. {np.sqrt(np.mean(rel[sel] ** 2)):.4f}, largest {np.max(np.abs(rel[sel])):.4f}"
            for lo, hi in ((0.5, 0.9), (0.1, 0.5), (0.0, 0.1)) for sel in [dm & (m_ / m0_ > lo) & (m_ / m0_ <= hi)] if sel.any()))
        if nbad:
            for ie, ig, ir, iM, i_s in np.argwhere(dm & (np.abs(dev) > tol))[:40]:
                print(f"   outside: eps {EPS[ie]}, n {gens[ig]}, r {RS[ir]}, M {MS[iM]}, s {S_VALUES[i_s]}: measured {m_[ie, ig, ir, iM, i_s]:.2f},"
                      f" measured minus predicted {dev[ie, ig, ir, iM, i_s]:+.2f} ± {dse[ie, ig, ir, iM, i_s]:.2f}")
        big = base & ~small_r[None, None, :, None, None]
        if big.any():
            print(f"   for comparison, r = 0.1 ({int(big.sum())} settings): r.m.s. {np.sqrt(np.mean(rel[big] ** 2)):.4f}, mean signed {np.mean(rel[big]):+.4f},"
                  f" largest {np.max(np.abs(rel[big])):.4f}, outside the same band {int((np.abs(dev)[big] > tol[big]).sum())}")
        for an, ap in alt.items():
            if it == 1 and an != "Poisson form":
                continue
            da = m_ - m0_ * ap[:, :, 1:, it] / ap[:, :, :1, it]
            print(f"   for comparison, {an}: r.m.s. {np.sqrt(np.mean((da / m_)[dm] ** 2)):.4f}, largest {np.max(np.abs(da / m_)[dm]):.4f},"
                  f" outside the same band {int((np.abs(da)[dm] > tol[dm]).sum())}")
        # absolute comparison
        s_ = se[:, :, 1:, it]
        dabs = m_ - p_; tabs = np.maximum(np.maximum(0.06 * m_, 2 * s_), 0.5)
        for lab, sel in (("C >= 10", inwin & (m_ >= 10.0) & small_r[None, None, :, None, None]),
                         ("5 <= C < 10", inwin & (m_ >= 5.0) & (m_ < 10.0) & small_r[None, None, :, None, None])):
            print(f"   for comparison, absolute capacity, r <= 0.03, {lab} ({int(sel.sum())} settings): r.m.s. {np.sqrt(np.mean((dabs / m_)[sel] ** 2)):.4f},"
                  f" largest {np.max(np.abs(dabs / m_)[sel]):.4f}, outside max(6 %, 2 s.e., 0.5): {int((np.abs(dabs)[sel] > tabs[sel]).sum())}")
    m0, p0 = meas[:, :, 0, 0], pred[:, :, 0, 0]
    d0 = (Z <= N / 20)[:, :, None, None] & (m0 >= 10.0)
    print(f"\nfor comparison, no input error ({int(d0.sum())} settings with C >= 10): r.m.s. relative deviation with the measured sign kernel"
          f" {np.sqrt(np.mean(((m0 - p0) / m0)[d0] ** 2)):.4f}, with the Poisson form {np.sqrt(np.mean(((m0 - alt['Poisson form'][:, :, 0, 0]) / m0)[d0] ** 2)):.4f}")

    # ---- half-maximum generations
    nbad4 = ncase = 0
    edges = np.full((2, len(EPS), len(RS), len(MS), len(S_VALUES), 2, 2), np.nan)   # (type, eps, r, M, s, rise|fall, measured|predicted)
    worst = 0.0
    for ie in range(len(EPS)):
        nh = int(np.flatnonzero(Z[ie] <= N / 20)[-1])                # index of n_hi
        for it in range(2):
            for ir in range(len(RS)):
                for iM in range(len(MS)):
                    for i_s in range(len(S_VALUES)):
                        cm = half_max_crossings(meas[ie, :nh + 1, ir + 1, it, iM, i_s])
                        cp = half_max_crossings(pred[ie, :nh + 1, ir + 1, it, iM, i_s])
                        for k in range(2):
                            if cp[k] is not None:
                                edges[it, ie, ir, iM, i_s, k, 1] = cp[k] + G0
                            if cm[k] is not None:
                                edges[it, ie, ir, iM, i_s, k, 0] = cm[k] + G0
                            if ir in RFORM and cp[k] is not None and 1.0 <= cp[k] <= nh - 1.0:
                                ncase += 1
                                dd = np.inf if cm[k] is None else abs(cm[k] - cp[k])
                                worst = max(worst, dd)
                                if dd > 0.5:
                                    nbad4 += 1
                                    print(f"   more than 0.5 generation apart: {('common', 'independent')[it]}, eps {EPS[ie]}, r {RS[ir]}, M {MS[iM]}, s {S_VALUES[i_s]},"
                                          f" {('rise', 'fall')[k]}: measured {np.nan if cm[k] is None else cm[k] + G0:.2f}, predicted {cp[k] + G0:.2f}")
    agrees["half-maximum"] = nbad4 == 0
    print(f"\nhalf-maximum generations (r <= 0.03): {ncase} predicted crossings, measured more than 0.5 generation away: {nbad4}, largest difference {worst:.3f} ->",
          "all within 0.5 generation" if agrees["half-maximum"] else "not all within 0.5 generation")
    for ie, eps in enumerate(EPS):
        for it, name in enumerate(("common", "independent")):
            print(f"   eps = {eps}, {name}, s = 0.2: n_rise measured/predicted and n_fall measured/predicted for r = {RS}")
            for iM, M in enumerate(MS):
                print(f"      M = {M:4d}: rise", " ".join(f"{edges[it, ie, ir, iM, 2, 0, 0]:5.2f}/{edges[it, ie, ir, iM, 2, 0, 1]:5.2f}" for ir in range(len(RS))),
                      "| fall", " ".join(f"{edges[it, ie, ir, iM, 2, 1, 0]:5.2f}/{edges[it, ie, ir, iM, 2, 1, 1]:5.2f}" for ir in range(len(RS))))

    print("\nsummary:", " | ".join(f"{k}: {'agrees' if v else 'differs'}" for k, v in agrees.items()),
          "| all agree:", "yes" if all(agrees.values()) else "no")
    np.savez_compressed("../results/input_error.npz", eps=np.array(EPS), Ms=np.array(MS), s_values=S_VALUES, rs=np.array(RS), gens=gens,
                        N=N, bound=bound, meas=meas, se=se, pred=pred, pred_poisson=alt["Poisson form"],
                        pred_leading=alt["leading order without the bound"], Z=Z, zgrid=zgrid, edges=edges,
                        domain_common=dom["common"], domain_independent=dom["independent"],
                        check_formula=formula, check_simulated=simulated)
    print(f"total time {time.time() - t0:.0f} s")
