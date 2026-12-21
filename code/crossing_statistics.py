"""Crossing statistics of the couplings: scaling, feature kernel and sign kernel.

Pool of P = 2^20 couplings, d = 3, b = 2 hierarchical lattice, J ~ N(0, 1), central temperature
T0 = 0.3 (or the value given as argument), generations n = 1..24, four pools with seeds [21, seed],
seed = 0..3. Feature f = tanh K^(n)(T).

Measured at every generation
 (i)  at 7 Gauss-Legendre nodes x_m of each window T = T0 (1 + eps x), eps = 0.03, 0.1, 0.3, from the pair
      (T, T (1 + 1e-9)):  s_n = <K^2>^(1/2);  q0 = <f^2>;  pK0 = density of K at zero (members with
      |K| < 0.05 s_n);  slopes a = dK/dlnT of those members (400 quantiles of |a| are stored);
      crossing rate per unit lnT (Kac-Rice): nu = pK0 <|a|>;
 (ii) at T0, for delta = 1e-8 .. 10^-0.5 (8 per decade), from the pair (T0, T0 (1 + delta)):
      D = <(K_a/s_a - K_b/s_b)^2>;  fd = <(f_a - f_b)^2>;  flip = P(sign K_a != sign K_b).

Printed:
 - exponents: log2 ratios per step n -> n+1 at T0, and their mean over n = 14..23 against the reference
   values with bands, slope scale chi0 = <a^2 | K ~ 0>^(1/2): d_s/2 = 1 +- 0.02; s_n: theta = 0.25519
   +- 0.005; nu: zeta = 0.7448 +- 0.02 (published values: Aspelmeier, Bray and Moore, PRL 89, 197202
   (2002));
 - rounded-step form of the feature kernel at small separation: for every delta with nu_n delta <= 0.05,
   the relative deviation of fd / 2 from 2 pK0 <a delta coth(a delta) - 1> (no free parameter; right-hand
   side from the slopes of (i)); band 10 % for n >= 10. Its limits are fd/2 = (2/3) pK0 <a^2> delta^2
   (smooth) and fd/2 = 2 nu delta - 2 pK0 (cusp);
 - sign kernel S_n(tau) = 1 - 2 flip as a function of tau = nu_n delta, interpolated at tau = 0.01,
   0.03, 0.1, 0.3, 0.6, 1, 1.5, 2; its spread over n = 14..24 (band 0.03 at every tau) and the distance
   of S_24 from exp(-2 tau) (Poisson crossings).

Run from code/ (about 7 minutes with four worker processes):
    python crossing_statistics.py        summary to standard output, saved as ../results/crossing_statistics_log.txt
    python crossing_statistics.py 0.5    the same at T0 = 0.5, saved as ../results/crossing_statistics_T0.5_log.txt
Output: ../results/crossing_statistics.npz, or ../results/crossing_statistics_T0.5.npz when a
temperature is given (arrays per pool, generation and node or delta; fd_pred: rounded-step form;
sign_kernel_tab: S_n at the tau above).
"""
import sys
import time
from multiprocessing import Pool
import numpy as np
import hsg

T0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
TAG = f"_T{T0:g}" if len(sys.argv) > 1 else ""
DEPTH, P, SEEDS = 24, 1 << 20, 4
EPS = (0.03, 0.1, 0.3)
XG, WG = np.polynomial.legendre.leggauss(7)
D0 = 1e-9
DELTAS = 10.0 ** np.arange(-8.0, -0.4999, 0.125)                 # 61 values
NQ = 400                                                         # stored quantiles of |a|
TAUS = np.array([0.01, 0.03, 0.1, 0.3, 0.6, 1.0, 1.5, 2.0])
NODE_T = np.array([T0 * (1.0 + e * x) for e in EPS for x in XG])  # 21 temperatures
NB_NODE = (len(NODE_T) + 1) // 2                                 # batches of two nodes
NB_DELTA = (len(DELTAS) + 2) // 3                                # batches of three deltas


def columns():
    nodes = np.concatenate([NODE_T, [T0]])[:2 * NB_NODE]
    cols = np.ravel(np.column_stack([nodes, nodes * (1.0 + D0)]))
    dl = np.concatenate([DELTAS, np.repeat(DELTAS[-1], 3 * NB_DELTA - len(DELTAS))]).reshape(NB_DELTA, 3)
    for row in dl:
        cols = np.concatenate([cols, [T0], T0 * (1.0 + row)])
    return cols


def run_seed(seed):
    nn = len(NODE_T)
    out = dict(s=np.zeros((DEPTH, nn)), q0=np.zeros((DEPTH, nn)), pK0=np.zeros((DEPTH, nn)),
               chi0=np.zeros((DEPTH, nn)), chi_thermal=np.zeros((DEPTH, nn)), chi_all=np.zeros((DEPTH, nn)),
               absa=np.zeros((DEPTH, nn)), kurt=np.zeros((DEPTH, nn)), quant=np.zeros((DEPTH, nn, NQ)),
               D=np.zeros((DEPTH, len(DELTAS))), fd=np.zeros((DEPTH, len(DELTAS))),
               flip=np.zeros((DEPTH, len(DELTAS))))
    qs = (np.arange(NQ) + 0.5) / NQ

    def visit(g, i, K):
        b = i // 4
        if b < NB_NODE:
            for c in range(2):
                m = 2 * b + c
                if m >= nn:
                    continue
                Ka, Kb = K[2 * c], K[2 * c + 1]
                s = np.sqrt(np.mean(Ka ** 2)); h = 0.05 * s
                near = np.abs(Ka) < h
                a = (Kb - Ka) / D0
                an = a[near]
                out["s"][g - 1, m] = s; out["q0"][g - 1, m] = np.mean(np.tanh(Ka) ** 2)
                out["pK0"][g - 1, m] = near.mean() / (2 * h)
                out["chi0"][g - 1, m] = np.sqrt(np.mean(an ** 2)); out["absa"][g - 1, m] = np.mean(np.abs(an))
                out["chi_thermal"][g - 1, m] = np.sqrt(np.mean(a[np.abs(Ka) < 0.25] ** 2))
                out["chi_all"][g - 1, m] = np.sqrt(np.mean(a ** 2))
                out["kurt"][g - 1, m] = np.mean(an ** 4) / np.mean(an ** 2) ** 2
                out["quant"][g - 1, m] = np.quantile(np.abs(an), qs)
        else:
            Ka = K[0]; sa = np.sqrt(np.mean(Ka ** 2)); fa = np.tanh(Ka)
            for c in range(3):
                j = 3 * (b - NB_NODE) + c
                if j >= len(DELTAS):
                    continue
                Kb = K[c + 1]; sb = np.sqrt(np.mean(Kb ** 2))
                out["D"][g - 1, j] = np.mean((Ka / sa - Kb / sb) ** 2)
                out["fd"][g - 1, j] = np.mean((fa - np.tanh(Kb)) ** 2)
                out["flip"][g - 1, j] = np.mean(np.signbit(Ka) != np.signbit(Kb))

    hsg.pool_columns([21, seed], P, DEPTH, columns(), visit, 4)
    return out


def mean_se(a):
    a = np.asarray(a, dtype=float)
    return a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True, linewidth=190)
    with Pool(SEEDS) as mp:
        res = mp.map(run_seed, range(SEEDS))
    R = {k: np.array([r[k] for r in res]) for k in res[0]}           # (seed, generation, ...)
    c0 = 3                                                           # node x = 0 of the first window: T0
    n = np.arange(1, DEPTH + 1)
    nu = R["pK0"] * R["absa"]                                        # per unit lnT
    print(f"pool P = {P}, {SEEDS} seeds, T0 = {T0}, generations 1..{DEPTH}   [{time.time() - t0:.0f} s]")
    print("\nat T0, mean over seeds:   n, s_n, q0, pK0 s_n, chi0, chi_thermal/chi0, <|a|>/chi0, kurtosis, nu")
    for g in range(DEPTH):
        m = {k: R[k][:, g, c0].mean() for k in ("s", "q0", "pK0", "chi0", "chi_thermal", "absa", "kurt")}
        print(f"{g + 1:3d} {m['s']:8.2f} {m['q0']:6.3f} {m['pK0'] * m['s']:6.3f} {m['chi0']:11.4g} "
              f"{m['chi_thermal'] / m['chi0']:6.3f} {m['absa'] / m['chi0']:6.3f} {m['kurt']:6.2f} {nu[:, g, c0].mean():10.4g}")

    # ---- exponents of the step ratios
    def ratio(q):
        return mean_se(np.log2(q[:, 1:, c0] / q[:, :-1, c0]))
    late = slice(13, 23)                                             # steps n = 14..23
    print("\nlog2 ratio per generation step n -> n+1 at T0 (mean over seeds)")
    agrees = {}
    for name, q, target, tol in (("chi0 (entropy)", R["chi0"], 1.0, 0.02), ("s_n (stiffness)", R["s"], 0.25519, 0.005),
                                 ("nu (crossings)", nu, 0.7448, 0.02)):
        m, se = ratio(q)
        per_seed = np.log2(q[:, 1:, c0] / q[:, :-1, c0])[:, late].mean(axis=1)
        mm, ss = per_seed.mean(), per_seed.std(ddof=1) / np.sqrt(SEEDS)
        ok = abs(mm - target) <= tol
        agrees["exponent of " + name] = ok
        print(f"  {name:16s}:", m)
        print(f"  {'':16s}  mean over n = 14..23: {mm:.4f} ± {ss:.4f}; reference {target} ± {tol}:", "inside" if ok else "outside")

    # ---- rounded-step form of the feature kernel
    quant = R["quant"].mean(axis=0)[:, c0]                           # (generation, NQ) slopes at T0
    pK0 = R["pK0"].mean(axis=0)[:, c0]; nu0 = nu.mean(axis=0)[:, c0]
    fd, fd_se = mean_se(R["fd"])
    pred = np.zeros_like(fd)
    for g in range(DEPTH):
        v = quant[g][None, :] * DELTAS[:, None]
        vs = np.maximum(v, 1e-12)
        pred[g] = 2 * pK0[g] * np.mean(np.where(v > 1e-4, vs / np.tanh(vs) - 1.0, v * v / 3.0), axis=1)
    rel = fd / 2 / pred - 1.0
    print("\nrounded-step form: fd/2 against 2 pK0 <a delta coth(a delta) - 1>; largest |relative deviation| over delta with nu delta <= 0.05")
    worst = {}
    for g in range(DEPTH):
        sel = nu0[g] * DELTAS <= 0.05
        worst[g + 1] = np.max(np.abs(rel[g, sel]))
        x = quant[g].mean() * DELTAS[sel]
        print(f"  n = {g + 1:2d}: {worst[g + 1]:6.3f}   (points {sel.sum():2d}, <|a|> delta from {x.min():.1e} to {x.max():.1e},"
              f" deviation at smallest / largest delta {rel[g, sel][0]:+.3f} / {rel[g, sel][-1]:+.3f})")
    agrees["rounded-step form"] = max(worst[g] for g in range(10, DEPTH + 1)) <= 0.10
    print("rounded-step form, n >= 10: largest |relative deviation| <= 0.10:", "yes" if agrees["rounded-step form"] else "no")

    # ---- sign kernel as a function of tau = nu delta
    Ssign = 1.0 - 2.0 * R["flip"].mean(axis=0)
    tab = np.full((DEPTH, len(TAUS)), np.nan)
    for g in range(DEPTH):
        tau = nu0[g] * DELTAS
        ok = (TAUS >= tau[0]) & (TAUS <= tau[-1])
        tab[g, ok] = np.interp(np.log(TAUS[ok]), np.log(tau), Ssign[g])
    print("\nsign kernel S_n(tau) at tau =", TAUS)
    print("  exp(-2 tau)     ", np.exp(-2 * TAUS))
    for g in range(7, DEPTH):
        print(f"  n = {g + 1:2d}          ", tab[g])
    spread = np.nanmax(tab[13:], axis=0) - np.nanmin(tab[13:], axis=0)
    agrees["sign kernel"] = bool(np.all(spread <= 0.03)) and not np.any(np.isnan(tab[13:]))
    print("  spread, n = 14..24", spread)
    print("  S_24 - exp(-2 tau)", tab[-1] - np.exp(-2 * TAUS))
    print("sign kernel, spread over n = 14..24 <= 0.03 at every tau:", "yes" if agrees["sign kernel"] else "no")

    print("\ninside the bands:", ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in agrees.items()))
    np.savez_compressed(f"../results/crossing_statistics{TAG}.npz", n=n, deltas=DELTAS, node_T=NODE_T, xg=XG, wg=WG, eps=np.array(EPS),
                        s=R["s"], q0=R["q0"], pK0=R["pK0"], chi0=R["chi0"], chi_thermal=R["chi_thermal"],
                        chi_all=R["chi_all"], absa=R["absa"], kurt=R["kurt"],
                        quant=R["quant"].mean(axis=0).astype(np.float32),
                        D=R["D"], fd=R["fd"], flip=R["flip"], fd_pred=pred, sign_kernel_tab=tab, taus=TAUS)
    print(f"total time {time.time() - t0:.0f} s")
