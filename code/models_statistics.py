"""Crossing statistics of further bond distributions and hierarchical lattices.

Models. The hierarchical lattice (b, p) replaces every bond by p parallel branches of b bonds in series:
length factor b, dimension d = 1 + ln p / ln b. Bonds have zero mean and unit variance.
    ref    (2, 4) Gaussian          reference model (d = 3)
    pmJ    (2, 4) +-1               same lattice, other bond distributions
    uni    (2, 4) uniform
    lap    (2, 4) Laplace
    d4     (2, 8) Gaussian          d = 4, b = 2
    b3     (3, 9) Gaussian          d = 3, b = 3
    b3pmJ  (3, 9) +-1               d = 3, b = 3, bimodal bonds
    d26    (2, 3) Gaussian          d = 2.585, just above the lower critical dimension of this family
    d2     (2, 2) Gaussian          d = 2, no spin-glass phase at any temperature
Temperature. T_c of each model from the flow of a pool (bisection, two seeds,
hsg.critical_temperature_g). ref is used at T0 = 0.3; every other model with a spin-glass phase at the
same fraction of its critical temperature, T0 = 0.3 T_c / T_c(ref), rounded to three decimals. d26 and
d2 are used at T0 = 0.1 (the flow of d26 is too slow for the bisection; the growth of its coupling at
T0 (1 + eps) is printed instead). Window half-width eps = 0.1.

Measured per model (pool P = 2^18, four seeds [61, model index, seed], generations 1..depth), as in
crossing_statistics.py and phase_crossing_statistics.py:
 (i)  at the 7 Gauss-Legendre nodes of the window, from the pair (T, T (1 + 1e-9)): s_n = <K^2>^(1/2),
      q0 = <tanh^2 K>, the fraction of couplings that are exactly zero ("atom"; +-1 bonds, first
      generations), pK0 = density of K at zero without the atom (members with 0 < |K| < 0.05 s_n),
      slopes a = dK/dlnT of those members (200 quantiles, mean, r.m.s. chi0), crossing rate per unit
      lnT (Kac-Rice) nu = pK0 <|a|>; Z = sign changes per feature in the window.
 (ii) at T0, for delta = 1e-8 .. 10^-0.5 (8 per decade): flip = P(sign K(T0) != sign K(T0 (1 + delta))),
      sign kernel S_n(tau) = 1 - 2 flip at tau = nu_n delta.

Printed checks, with their tolerances in parentheses:
 code       the general recursion against a brute-force sum over the internal spins of one unit, for
            (2, 4), (2, 2), (2, 3), (3, 3) (1e-12); hsg.pool_columns_g with (2, 4) Gaussian bonds
            reproduces hsg.pool_columns exactly; ref at generation 20, node T0: s_n, pK0 and nu against
            crossing_statistics.npz (other pool, other seeds; 3 %).
 exponents  per generation, mean over the steps n -> n+1 (b = 2: n = 12..19; b = 3: n = 8..12), every
            model except d2 (d26 is printed only: its coupling grows by a factor 1.03 per generation):
            slope scale chi0 against (1/2) log2 p, i.e. the surface dimension d_s = d - 1
            (0.02 log2 b); crossing rate against (1/2) log2 p - theta, theta the measured exponent of
            s_n (0.02 log2 b); for pmJ, uni and lap, theta against the published 0.25519 (0.005).
 collapse   sign kernel S_n(tau) at tau = 0.01, 0.03, 0.1, 0.3, 0.6, 1, 1.5, 2: spread over the late
            generations (b = 2: n = 16..20; b = 3: n = 10..13), every model except d2 (0.03).
 kernel     last generation against the kernel of the reference model (crossing_statistics.npz,
            generation 24) at the same tau: pmJ, uni, lap (same lattice) and b3, b3pmJ (same
            dimension) (0.03); d4 and d26 are printed only.
 control    d2: s_n at T0 falls at every step n = 1..9 and is below 1e-3 at generation 20; d26: s_n at
            T0 (1 + eps) rises at every step n = 1..19.
Also printed: critical temperatures, the statistics by generation, atoms, pK0 s_n.

Writes ../results/models_statistics.npz, read by the other scripts on these models.
Run from code/ after crossing_statistics.py (about 16 minutes with 9 worker processes):
    python models_statistics.py | tee ../results/models_statistics_log.txt
Reduced run (seeds shifted by 500, pool 2^16, two seeds, output to the given folder):
    python models_statistics.py dry <output folder>
"""
import sys
import time
from multiprocessing import Pool
import numpy as np
import hsg

DRY = len(sys.argv) > 2 and sys.argv[1] == "dry"
OUT = sys.argv[2] if DRY else "../results"
SEED_SHIFT = 500 if DRY else 0
MODELS = [("ref", (2, 4), "gauss", 20), ("pmJ", (2, 4), "bimodal", 20), ("uni", (2, 4), "uniform", 20),
          ("lap", (2, 4), "laplace", 20), ("d4", (2, 8), "gauss", 20), ("b3", (3, 9), "gauss", 13),
          ("b3pmJ", (3, 9), "bimodal", 13), ("d26", (2, 3), "gauss", 20), ("d2", (2, 2), "gauss", 20)]
NAMES = [m[0] for m in MODELS]
SAME_LATTICE = ("pmJ", "uni", "lap")
SAME_DIMENSION = ("b3", "b3pmJ")
FIXED_T0 = {"ref": 0.3, "d26": 0.1, "d2": 0.1}
EPS = 0.1
P = 1 << 16 if DRY else 1 << 18
SEEDS = (0, 1) if DRY else (0, 1, 2, 3)
DMAX = 20
XG, WG = np.polynomial.legendre.leggauss(7)
D0 = 1e-9
DELTAS = 10.0 ** np.arange(-8.0, -0.4999, 0.125)                 # 61 values
NQ = 200
NMIN = 20
TAUS = np.array([0.01, 0.03, 0.1, 0.3, 0.6, 1.0, 1.5, 2.0])
WORKERS = 9
REF = "../results/crossing_statistics.npz"


def late_steps(b):
    return (11, 19) if b == 2 else (7, 12)          # index range of steps n -> n+1 (0-based start n-1)


def late_gens(b):
    return (15, 20) if b == 2 else (9, 13)          # index range of generations for the kernel


def tc_task(args):
    im, seed = args
    _, lat, dist, _ = MODELS[im]
    return hsg.critical_temperature_g(lat, dist, P=P, seed=71 + SEED_SHIFT + seed)


def stats_task(args):
    im, seed, T0 = args
    name, lat, dist, depth = MODELS[im]
    nodes = T0 * (1.0 + EPS * XG)
    cols = np.ravel(np.column_stack([nodes, nodes * (1.0 + D0)]))                # 14 columns
    nbd = (len(DELTAS) + 2) // 3
    dl = np.concatenate([DELTAS, np.repeat(DELTAS[-1], 3 * nbd - len(DELTAS))]).reshape(nbd, 3)
    for row in dl:
        cols = np.concatenate([cols, [T0], T0 * (1.0 + row)])
    cols = np.concatenate([cols, [T0 * (1.0 + EPS), T0 * (1.0 - EPS)]])          # ends of the window (control)
    out = dict(s=np.zeros((DMAX, 7)), q0=np.zeros((DMAX, 7)), pK0=np.zeros((DMAX, 7)), atom=np.zeros((DMAX, 7)),
               chi0=np.zeros((DMAX, 7)), absa=np.zeros((DMAX, 7)), nnear=np.zeros((DMAX, 7)),
               quant=np.zeros((DMAX, 7, NQ)), flip=np.full((DMAX, len(DELTAS)), np.nan), s_ends=np.zeros((DMAX, 2)))
    qs = (np.arange(NQ) + 0.5) / NQ

    def visit(g, i, K):
        if i < 14:
            for c in range(K.shape[0] // 2):
                m = i // 2 + c
                Ka, Kb = K[2 * c], K[2 * c + 1]
                s = np.sqrt(np.mean(Ka ** 2)); h = 0.05 * s
                out["s"][g - 1, m] = s
                if s < 1e-100:
                    continue
                zero = Ka == 0.0
                near = (np.abs(Ka) < h) & ~zero
                out["q0"][g - 1, m] = np.mean(np.tanh(Ka) ** 2); out["atom"][g - 1, m] = zero.mean()
                out["pK0"][g - 1, m] = near.mean() / (2 * h); out["nnear"][g - 1, m] = near.sum()
                if near.sum() >= NMIN:
                    an = np.abs((Kb[near] - Ka[near]) / D0)
                    out["absa"][g - 1, m] = an.mean(); out["chi0"][g - 1, m] = np.sqrt(np.mean(an ** 2))
                    out["quant"][g - 1, m] = np.quantile(an, qs)
        elif i < 14 + 4 * nbd:
            b = (i - 14) // 4
            Ka = K[0]
            for c in range(3):
                j = 3 * b + c
                if j < len(DELTAS):
                    out["flip"][g - 1, j] = np.mean(np.signbit(Ka) != np.signbit(K[c + 1]))
        else:
            out["s_ends"][g - 1] = np.sqrt(np.mean(K ** 2, axis=1))

    # batches: 7 pairs of node columns (2 columns each), then groups of 4 (T0 and three deltas), then the two ends
    def run(cols_part, offset, batch):
        hsg.pool_columns_g([61 + SEED_SHIFT, im, seed], P, depth, cols_part, lambda g, i, K: visit(g, i + offset, K), batch, lat, dist)
    run(cols[:14], 0, 2)
    run(cols[14:14 + 4 * nbd], 14, 4)
    run(cols[14 + 4 * nbd:], 14 + 4 * nbd, 2)
    return out


def load():
    """Results of this script for the other scripts: dict of arrays and the list of model names."""
    return np.load(f"{OUT}/models_statistics.npz")


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    checks = {}
    # ---- code checks
    unit = {bp: hsg.check_unit_g(*bp, trials=4) for bp in ((2, 4), (2, 2), (2, 3), (3, 3))}
    A, B = [], []
    hsg.pool_columns([7, 1], 4096, 6, np.array([0.3, 0.31]), lambda g, i, K: A.append(K.copy()), 2)
    hsg.pool_columns_g([7, 1], 4096, 6, np.array([0.3, 0.31]), lambda g, i, K: B.append(K.copy()), 2)
    same = all(np.array_equal(a, b) for a, b in zip(A, B))
    print("unit check, largest difference:", {k: float(v) for k, v in unit.items()}, "| pool_columns_g reproduces pool_columns:", same)

    with Pool(WORKERS) as mp:
        tcs = np.array(mp.map(tc_task, [(im, s) for im in range(len(MODELS)) for s in (0, 1)])).reshape(len(MODELS), 2, 2)
        print(f"critical temperatures done [{time.time() - t0:.0f} s]", flush=True)
        tc_mid = np.sqrt(tcs[:, :, 0] * tcs[:, :, 1]).mean(axis=1)
        T0s = np.array([FIXED_T0.get(n, np.nan) for n in NAMES])
        for im, n in enumerate(NAMES):
            if n not in FIXED_T0:
                T0s[im] = round(0.3 * tc_mid[im] / tc_mid[0], 3)
        res = mp.map(stats_task, [(im, s, float(T0s[im])) for im in range(len(MODELS)) for s in SEEDS], chunksize=1)
    R = {k: np.array([r[k] for r in res]).reshape(len(MODELS), len(SEEDS), *res[0][k].shape) for k in res[0]}
    nu = R["pK0"] * R["absa"]                                        # (model, seed, gen, node), per unit lnT
    Z = EPS * np.sum(WG * nu / (1.0 + EPS * XG), axis=3).mean(axis=1)   # (model, gen)
    c0 = 3
    print(f"pool P = {P}, {len(SEEDS)} seeds, statistics done [{time.time() - t0:.0f} s]")
    print("\nmodel, lattice, bonds, d | T_c brackets of the two seeds | T0 | T0 / T_c")
    for im, (n, lat, dist, depth) in enumerate(MODELS):
        print(f"  {n:6s} {lat} {dist:8s} d = {1 + np.log(lat[1]) / np.log(lat[0]):.3f} | {tcs[im, 0]} {tcs[im, 1]} | {T0s[im]:.3f} | {T0s[im] / tc_mid[im]:.3f}")

    def ratio(q, im, lo, hi):
        with np.errstate(all="ignore"):
            per_seed = np.log2(q[im, :, lo + 1:hi + 1] / q[im, :, lo:hi]).mean(axis=1)
        return per_seed.mean(), per_seed.std(ddof=1) / np.sqrt(len(SEEDS))

    tab = np.full((len(MODELS), DMAX, len(TAUS)), np.nan)
    flip = np.nanmean(R["flip"], axis=1)                              # (model, gen, delta)
    nu0 = nu.mean(axis=1)[:, :, c0]                                   # (model, gen)
    ok_a = ok_b = ok_c = ok_2 = True
    kernel_gap = {}
    G = np.load(REF)
    nu_ref = (G["pK0"] * G["absa"]).mean(axis=0)[:, 3]; S_ref = 1.0 - 2.0 * G["flip"].mean(axis=0)
    ref_tab = np.interp(np.log(TAUS), np.log(nu_ref[23] * G["deltas"]), S_ref[23])
    for im, (n, lat, dist, depth) in enumerate(MODELS):
        b, p = lat
        print(f"\n{n}: n, s_n, q0, atom, pK0 s_n, chi0, nu, Z (window)   [node T0, mean over seeds]")
        for g in range(depth):
            m = {k: R[k][im, :, g, c0].mean() for k in ("s", "q0", "atom", "pK0", "chi0")}
            print(f"  {g + 1:3d} {m['s']:10.4g} {m['q0']:6.3f} {m['atom']:9.2e} {m['pK0'] * m['s']:6.3f} {m['chi0']:11.4g} {nu0[im, g]:10.4g} {Z[im, g]:9.3g}")
        if n == "d2":
            continue
        lo, hi = late_steps(b)
        th, th_se = ratio(R["s"][..., c0], im, lo, hi); ch, ch_se = ratio(R["chi0"][..., c0], im, lo, hi); zt, zt_se = ratio(nu[..., c0], im, lo, hi)
        tol = 0.02 * np.log2(b); chi_t = 0.5 * np.log2(p)
        a_ok = abs(ch - chi_t) <= tol; b_ok = abs(zt - (chi_t - th)) <= tol
        if n != "d26":
            ok_a &= bool(a_ok); ok_b &= bool(b_ok)
        line = (f"  exponents {n}: per generation, steps {lo + 1}..{hi}: theta {th:.4f} ± {th_se:.4f}; chi0 {ch:.4f} ± {ch_se:.4f} (theory {chi_t:.4f}, tol {tol:.3f}) {'ok' if a_ok else 'OUT'};"
                f" nu {zt:.4f} ± {zt_se:.4f} (chi - theta = {chi_t - th:.4f}) {'ok' if b_ok else 'OUT'}; per log2 length: theta {th / np.log2(b):.4f}, zeta {zt / np.log2(b):.4f}")
        if n in SAME_LATTICE:
            c_ok = abs(th - 0.25519) <= 0.005; ok_c &= bool(c_ok)
            line += f"; theta against 0.25519 {'ok' if c_ok else 'OUT'}"
        print(line)
        for g in range(depth):
            tau = nu0[im, g] * DELTAS
            if nu0[im, g] <= 0 or np.any(np.isnan(flip[im, g])):
                continue
            okt = (TAUS >= tau[0]) & (TAUS <= tau[-1])
            tab[im, g, okt] = np.interp(np.log(TAUS[okt]), np.log(tau), 1.0 - 2.0 * flip[im, g])
        glo, ghi = late_gens(b)
        sub = tab[im, glo:ghi]
        spread = np.nanmax(sub, axis=0) - np.nanmin(sub, axis=0)
        s_ok = bool(np.all(spread <= 0.03)) and not np.any(np.isnan(sub)); ok_2 &= s_ok
        diff = tab[im, depth - 1] - ref_tab
        kernel_gap[n] = float(np.max(np.abs(diff)))
        print(f"  collapse {n}: S_n(tau) at tau = {TAUS}")
        for g in range(glo, ghi):
            print(f"      n = {g + 1:2d}  {tab[im, g]}")
        print(f"      spread {spread} {'ok' if s_ok else 'OUT'}")
        print(f"  kernel {n}: last generation minus reference kernel {diff}; largest {kernel_gap[n]:.4f}")
    checks["code"] = bool(max(unit.values()) <= 1e-12 and same)
    i20 = 19
    refs = dict(s=G["s"].mean(axis=0)[i20, 3], pK0=G["pK0"].mean(axis=0)[i20, 3], nu=nu_ref[i20])
    mine = dict(s=R["s"][0, :, i20, c0].mean(), pK0=R["pK0"][0, :, i20, c0].mean(), nu=nu0[0, i20])
    rel = {k: float(mine[k] / refs[k] - 1.0) for k in refs}
    checks["code"] &= bool(max(abs(v) for v in rel.values()) <= 0.03)
    print(f"\nref against crossing_statistics at generation 20 (relative difference): {rel}; code checks within tolerance:", "yes" if checks["code"] else "no")
    checks["exponents"] = bool(ok_a and ok_b and ok_c); checks["collapse"] = bool(ok_2)
    checks["kernel, same lattice"] = bool(all(kernel_gap[n] <= 0.03 for n in SAME_LATTICE))
    checks["kernel, same dimension"] = bool(all(kernel_gap[n] <= 0.03 for n in SAME_DIMENSION))
    print("reference kernel (crossing_statistics) at the same tau:", ref_tab, "| exp(-2 tau):", np.exp(-2 * TAUS))
    i2, i26 = NAMES.index("d2"), NAMES.index("d26")
    s2 = R["s"][i2, :, :, c0].mean(axis=0); s26 = R["s_ends"][i26, :, :, 0].mean(axis=0)
    checks["control"] = bool(np.all(np.diff(s2[:10]) < 0) and s2[19] < 1e-3 and np.all(np.diff(s26[:20]) > 0))
    print(f"control: d2 s_n at T0, n = 1..10: {s2[:10]}, at n = 20: {s2[19]:.3g}; d26 s_n at T0 (1 + eps), n = 1, 5, 10, 15, 20: {s26[[0, 4, 9, 14, 19]]}")
    print("\nwithin tolerance:", " | ".join(f"{k}: {'yes' if v else 'no'}" for k, v in checks.items()))
    np.savez_compressed(f"{OUT}/models_statistics.npz", names=np.array(NAMES), lattices=np.array([m[1] for m in MODELS]), depths=np.array([m[3] for m in MODELS]),
                        tc=tcs, tc_mid=tc_mid, T0=T0s, eps=EPS, xg=XG, wg=WG, deltas=DELTAS, taus=TAUS,
                        s=R["s"], q0=R["q0"], atom=R["atom"], pK0=R["pK0"], chi0=R["chi0"], absa=R["absa"], nnear=R["nnear"],
                        quant=R["quant"].mean(axis=1).astype(np.float32), flip=flip, s_ends=R["s_ends"], Z=Z, nu0=nu0,
                        sign_kernel_tab=tab, ref_tab=ref_tab)
    print(f"total time {time.time() - t0:.0f} s")
