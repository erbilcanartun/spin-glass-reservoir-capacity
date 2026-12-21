"""Extrapolation of the crossing prediction of the capacity across generations.

The crossing prediction (hsg.CrossingSpectrum(nodes, kernel).capacity_steps(M, s, centre=False), 100
slope classes, seven Gauss-Legendre nodes per window, as in capacity_comparison.predict_task) is
evaluated with crossing statistics measured at one generation n0 and carried to n > n0 by the scaling
of temperature chaos. With dn = n - n0, at every temperature node of a window:
    density of K at zero      rho_0(n) = rho_0(n0) 2^(-theta dn)        (coupling scale ~ L^theta)
    slopes at the zeros       a(n)     = a(n0) 2^(d_s/2 dn)             (entropy difference ~ L^(d_s/2))
    sign kernel               S(tau) of generation n0, as a function of tau = nu |x - x'|
so that the crossing rate grows as 2^(zeta dn), zeta = d_s/2 - theta. Nothing is fitted to a capacity.

Inputs (no new simulation):
 - calibration: the pooled statistics of crossing_statistics.py (four pools of 2^20 couplings per
   temperature; ../results/crossing_statistics.npz and crossing_statistics_T0.5.npz), generation n0 only;
 - measured capacities: six measurement pools of 32768 couplings per window (T0 = 0.3:
   capacity_comparison.py, seeds 0..5; T0 = 0.5: capacity_comparison.py, seeds 0..2, and
   calibration_replicas.py, seeds 3..5), mean and standard error over the six pools; these pools are
   independent of the calibration pools;
 - settings: the domain of the main comparison stored in ../results/capacity_comparison.npz (key
   dom_printed: Kbar_n >= 10, 1 <= Z <= N/20, C >= 10) at generations n >= 15, so that the extrapolation
   and the same-generation prediction are compared on identical settings.

Predictions (array keys pred_<name>_T0.3 and pred_<name>_T0.5):
 - X1: n0 = 14 with the published exponents theta = 0.25519 (Aspelmeier, Bray and Moore, PRL 89, 197202
   (2002)) and d_s/2 = 1 for the lattice (2,4). n0 = 14 is the smallest generation whose measured sign
   kernel reaches tau > 4 at both temperatures. No quantity from n > 14 enters.
 - X2: n0 = 14 with the effective exponents of the calibration at generations 10..14 (least-squares
   slopes of log2 rho_0 and of log2 <|a|> against n at every node, averaged over the seven nodes of a
   window). No quantity from n > 14 enters.
 - theta=0.205, theta=0.305: published exponents with theta shifted by -0.05 and +0.05 (zeta = 0.795,
   0.695), which shows whether the comparison resolves theta to within 0.05;
 - frozen: the statistics of generation 14 without scaling;
 - n0=16, n0=18, n0=20: published exponents from a later starting generation;
 - L_T*, Q_T*: extrapolations of the measured capacity that use no crossing statistics, a straight line
   through log2 C at n = 11..14 and a parabola through n = 10..14, for every (window, M, s), cut at
   M / (1 + s^2).

Printed for each prediction: number of settings, settings outside the band of agreement
max(6 % of C_meas, 2 s.e., 0.5), r.m.s., mean signed (measured - predicted) and largest relative
deviation; whether every setting is inside the band with an r.m.s. of at most 4 %, and the largest
distance n - n0 up to which this holds; the bootstrap standard error of the r.m.s. (six measurement
pools resampled per window, 5000 draws, seed 20261205, calibration held fixed); the statistics by
n - n0 and by window; the settings outside the band.

Run from code/ (about one minute with nine worker processes):
    python extrapolation.py          summary to standard output, saved as ../results/extrapolation_log.txt
    python extrapolation.py check    identity at n = n0 with the stored same-generation prediction
Output: ../results/extrapolation.npz.
"""
import sys
import time
from multiprocessing import Pool
import numpy as np
import hsg
import capacity_comparison as cc

RESULTS = "../results"
THETA_LIT, DS_HALF = 0.25519, 1.0
N0_PRIMARY = 14
FIT_GENS = (10, 11, 12, 13, 14)
WORKERS = 9
EPS, MS, S_VALUES, DEPTH = cc.EPS, cc.MS, cc.S_VALUES, cc.DEPTH


def calibration(ir):
    A = np.load(cc.RUNS[ir]["kernel"])
    return dict(xg=A["xg"], wg=A["wg"], pK0=A["pK0"].mean(axis=0), quant=A["quant"],
                absa=A["absa"].mean(axis=0), nu0=(A["pK0"] * A["absa"]).mean(axis=0)[:, 3],
                flip=A["flip"].mean(axis=0), deltas=A["deltas"])


def effective_exponents(ir, ie):
    """theta and d_s/2 from the calibration at generations FIT_GENS only."""
    c = calibration(ir); g = np.array(FIT_GENS) - 1; n = np.array(FIT_GENS, dtype=float)
    cols = slice(7 * ie, 7 * ie + 7)
    th = -np.mean([np.polyfit(n, np.log2(c["pK0"][g, m]), 1)[0] for m in range(cols.start, cols.stop)])
    ds = np.mean([np.polyfit(n, np.log2(c["absa"][g, m]), 1)[0] for m in range(cols.start, cols.stop)])
    return float(th), float(ds)


def predict_task(args):
    """Crossing prediction at generation index g from the statistics of generation index g0."""
    ir, ie, g, g0, theta, ds, mask = args
    c = calibration(ir); eps = EPS[ie]; dn = g - g0
    kern = (c["nu0"][g0] * c["deltas"], 1.0 - 2.0 * c["flip"][g0])
    nodes = [(c["wg"][m], 0.5, c["pK0"][g0, 7 * ie + m] * 2.0 ** (-theta * dn),
              c["quant"][g0, 7 * ie + m] * 2.0 ** (ds * dn) * eps / (1.0 + eps * c["xg"][m])) for m in range(7)]
    sp = hsg.CrossingSpectrum(nodes, kernel=kern)
    out = np.full((len(MS), len(S_VALUES)), np.nan)
    for iM, i_s in np.argwhere(mask):
        out[iM, i_s] = sp.capacity_steps(MS[iM], S_VALUES[i_s], centre=False)
    return out


def measured(ref, extra, ir):
    tag = f"T{cc.RUNS[ir]['T0']:g}"
    caps = ref[f"caps_seed_{tag}"]                                    # (pool, eps, n, M, s)
    if ir == 1:
        caps = np.concatenate([caps, extra], axis=0)                  # calibration_replicas: (seed 3..5, eps, n, M, s)
    assert caps.shape[0] == 6
    return caps


def stats(meas, se, pred, dom):
    dev = meas - pred; tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5); rel = dev / meas
    n = int(dom.sum())
    if n == 0:
        return dict(n=0, nbad=0, rms=np.nan, mean=np.nan, worst=np.nan, ok=False)
    nbad = int((np.abs(dev)[dom] > tol[dom]).sum()); rms = float(np.sqrt(np.mean(rel[dom] ** 2)))
    return dict(n=n, nbad=nbad, rms=rms, mean=float(np.mean(rel[dom])), worst=float(np.max(np.abs(rel[dom]))),
                ok=nbad == 0 and rms <= 0.04)


def line(name, st, inside=False):
    if st["n"] == 0:
        return f"{name}: no settings"
    return (f"{name}: {st['n']} settings; outside the band {st['nbad']}; r.m.s. {100 * st['rms']:.2f} %; mean signed"
            f" (measured - predicted) {100 * st['mean']:+.2f} %; largest {100 * st['worst']:.1f} %"
            + (" -> " + ("all inside the band, r.m.s. <= 4 %" if st["ok"] else "not all inside the band or r.m.s. > 4 %") if inside else ""))


def reach(meas, se, pred, dom, g0):
    """Largest D such that the settings with n - n0 <= D are all inside the band with an r.m.s. of at most 4 %; 0 if none."""
    gens = np.arange(DEPTH)[None, :, None, None]; best = 0
    for D in range(1, DEPTH - g0):
        st = stats(meas, se, pred, dom & (gens - g0 <= D))
        if st["n"] and st["ok"]:
            best = D
        elif st["n"]:
            break
    return best


def boot_rms(caps, pred, dom, draws=5000, seed=20261205):
    rng = np.random.default_rng(seed); out = np.empty(draws)
    for d in range(draws):
        idx = rng.integers(0, 6, size=(6, len(EPS)))
        m = np.stack([caps[idx[:, ie], ie].mean(axis=0) for ie in range(len(EPS))])
        out[d] = np.sqrt(np.mean((((m - pred) / m)[dom]) ** 2))
    return float(out.std(ddof=1))


def curve_baseline(meas, gens_fit, degree):
    """Polynomial in n through log2 of the measured mean capacity at gens_fit, cut at M / (1 + s^2)."""
    n = np.array(gens_fit, dtype=float); g = np.array(gens_fit) - 1; allg = np.arange(1, DEPTH + 1, dtype=float)
    out = np.empty_like(meas)
    for ie in range(len(EPS)):
        for iM, M in enumerate(MS):
            for i_s, s in enumerate(S_VALUES):
                co = np.polyfit(n, np.log2(meas[ie, g, iM, i_s]), degree)
                out[ie, :, iM, i_s] = np.minimum(2.0 ** np.polyval(co, allg), M / (1.0 + s * s))
    return out


def check():
    """Identity at dn = 0: the extrapolation code at n = n0 reproduces the stored same-generation prediction."""
    ref = np.load(RESULTS + "/capacity_comparison.npz"); t0 = time.time()
    for ir in range(2):
        tag = f"T{cc.RUNS[ir]['T0']:g}"; g0 = N0_PRIMARY - 1
        out = predict_task((ir, 1, g0, g0, THETA_LIT, DS_HALF, np.ones((len(MS), len(S_VALUES)), bool)))
        np.testing.assert_allclose(out, ref[f"printed_{tag}"][1, g0], rtol=1e-9)
        print(f"{tag}: identity at n = n0 = {N0_PRIMARY}, eps = {EPS[1]}: 15 values reproduced [{time.time() - t0:.0f} s]")
        print(f"   effective exponents from generations {FIT_GENS} (theta, d_s/2) by window:",
              [tuple(round(v, 4) for v in effective_exponents(ir, ie)) for ie in range(len(EPS))])


def run():
    t0 = time.time()
    ref = np.load(RESULTS + "/capacity_comparison.npz")
    extra = np.load(RESULTS + "/calibration_replicas.npz")["extra_caps"]
    variants = [("X1", N0_PRIMARY, THETA_LIT, DS_HALF), ("X2", N0_PRIMARY, None, None),
                ("theta=0.205", N0_PRIMARY, 0.205, DS_HALF), ("theta=0.305", N0_PRIMARY, 0.305, DS_HALF),
                ("frozen", N0_PRIMARY, 0.0, 0.0),
                ("n0=16", 16, THETA_LIT, DS_HALF), ("n0=18", 18, THETA_LIT, DS_HALF), ("n0=20", 20, THETA_LIT, DS_HALF)]
    tasks, eff = [], {}
    for ir in range(2):
        dom = ref[f"dom_printed_T{cc.RUNS[ir]['T0']:g}"]
        for name, n0, th, ds in variants:
            for ie in range(len(EPS)):
                if th is None:
                    eff[ir, ie] = effective_exponents(ir, ie)
                the, dse = (th, ds) if th is not None else eff[ir, ie]
                for g in range(n0, DEPTH):
                    if dom[ie, g].any():
                        tasks.append((name, (ir, ie, g, n0 - 1, the, dse, dom[ie, g])))
    with Pool(WORKERS) as mp:
        res = mp.map(predict_task, [t[1] for t in tasks], chunksize=1)
    print(f"{len(tasks)} spectra done [{time.time() - t0:.0f} s]", flush=True)

    save, inside = {}, {}
    for ir in range(2):
        T0 = cc.RUNS[ir]["T0"]; tag = f"T{T0:g}"
        dom_all = ref[f"dom_printed_{tag}"]; caps = measured(ref, extra, ir)
        meas = caps.mean(axis=0); se = caps.std(axis=0, ddof=1) / np.sqrt(6.0)
        printed = ref[f"printed_{tag}"]
        pred = {}
        for (name, a), r in zip(tasks, res):
            if a[0] == ir:
                pred.setdefault(name, np.full(meas.shape, np.nan))[a[1], a[2]] = r
        gens = np.arange(DEPTH)[None, :, None, None]
        dom = dom_all & (gens >= N0_PRIMARY)                              # generations n >= 15
        print(f"\n================ T0 = {T0}: {int(dom.sum())} settings of the main comparison with n >= {N0_PRIMARY + 1} ================")
        print("effective exponents of n = 10-14 (theta, d_s/2) by window:", [tuple(round(v, 4) for v in eff[ir, ie]) for ie in range(len(EPS))])
        print("--- extrapolation from n0 = 14 ---")
        for name, key in (("X1", "published exponents, T0 = 0." + "35"[ir]), ("X2", "effective exponents of n = 10-14, T0 = 0." + "35"[ir])):
            st = stats(meas, se, pred[name], dom); inside[key] = st["ok"]
            label = "theta = 0.25519, d_s/2 = 1" if name == "X1" else "fitted to the calibration at n = 10-14"
            print(line(f"{key} ({label})", st, inside=True)
                  + f"; bootstrap s.e. of the r.m.s. {100 * boot_rms(caps, pred[name], dom):.2f} points;"
                  f" largest distance with all inside and r.m.s. <= 4 %: {reach(meas, se, pred[name], dom, N0_PRIMARY - 1)}")
        print("--- other predictions on the same settings ---")
        st = stats(meas, se, printed, dom)
        print(line("same-generation statistics", st)
              + f"; bootstrap s.e. {100 * boot_rms(caps, printed, dom):.2f} points")
        for name in ("theta=0.205", "theta=0.305", "frozen"):
            st = stats(meas, se, pred[name], dom)
            print(line(f"published exponents with {name}" if name != "frozen" else "statistics of n = 14 without scaling", st)
                  + f"; all inside the band with r.m.s. <= 4 %: {'yes' if st['ok'] else 'no'}")
        for nm, fit, deg in (("baseline L: line through log2 C, n = 11..14", (11, 12, 13, 14), 1),
                             ("baseline Q: parabola through log2 C, n = 10..14", (10, 11, 12, 13, 14), 2)):
            usable = np.isfinite(np.log2(meas[:, np.array(fit) - 1])).all(axis=1)[:, None]
            b = curve_baseline(np.maximum(meas, 1e-300), fit, deg); save[f"{nm[9]}_{tag}"] = b
            st = stats(meas, se, b, dom & usable)
            print(line(nm, st) + f"; all inside the band with r.m.s. <= 4 %: {'yes' if st['ok'] else 'no'}")
        for name, n0 in (("n0=16", 16), ("n0=18", 18), ("n0=20", 20)):
            d = dom_all & (gens >= n0); st = stats(meas, se, pred[name], d)
            print(line(f"published exponents from {name} (n > {n0})", st) + f"; all inside the band with r.m.s. <= 4 %: {'yes' if st['ok'] else 'no'}")
        print("by dn = n - 14: settings; r.m.s. % and mean signed % for published exponents | effective exponents of n = 10-14 | same-generation statistics")
        for D in range(1, DEPTH - N0_PRIMARY + 1):
            d = dom & (gens == N0_PRIMARY - 1 + D)
            if d.any():
                row = f"  dn = {D:2d}: {int(d.sum()):3d} |"
                for p in (pred["X1"], pred["X2"], printed):
                    st = stats(meas, se, p, d); row += f" {100 * st['rms']:5.2f} {100 * st['mean']:+6.2f} ({st['nbad']} out) |"
                print(row)
        print("by window (eps): r.m.s. % for published exponents | effective exponents of n = 10-14 | same-generation statistics")
        for ie, eps in enumerate(EPS):
            d = dom & (np.arange(len(EPS))[:, None, None, None] == ie)
            print(f"  eps = {eps}: {int(d.sum()):3d} |" + "".join(f" {100 * stats(meas, se, p, d)['rms']:5.2f} |" for p in (pred["X1"], pred["X2"], printed)))
        for name in ("X1", "X2"):
            dev = meas - pred[name]; tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5)
            bad = np.argwhere(dom & (np.abs(dev) > tol))
            print(f"settings outside the band, {'published exponents' if name == 'X1' else 'effective exponents of n = 10-14'}: {len(bad)}" + (" (first 30)" if len(bad) > 30 else ""))
            for ie, g, iM, i_s in bad[:30]:
                print(f"   eps {EPS[ie]}, n {g + 1}, M {MS[iM]}, s {S_VALUES[i_s]}: measured {meas[ie, g, iM, i_s]:.2f} ± {se[ie, g, iM, i_s]:.2f},"
                      f" extrapolated {pred[name][ie, g, iM, i_s]:.2f}, same-generation {printed[ie, g, iM, i_s]:.2f}")
        save.update({f"meas_{tag}": meas, f"se_{tag}": se, f"dom_{tag}": dom, f"printed_{tag}": printed,
                     **{f"pred_{k}_{tag}": v for k, v in pred.items()}})

    print("\nall settings inside the band with r.m.s. <= 4 %:", " | ".join(f"{k}: {'yes' if v else 'no'}" for k, v in sorted(inside.items())))
    print("published exponents, both temperatures:", "yes" if inside["published exponents, T0 = 0.3"] and inside["published exponents, T0 = 0.5"] else "no",
          "| effective exponents of n = 10-14, both temperatures:", "yes" if inside["effective exponents of n = 10-14, T0 = 0.3"] and inside["effective exponents of n = 10-14, T0 = 0.5"] else "no")
    np.savez_compressed(RESULTS + "/extrapolation.npz", eps=np.array(EPS), Ms=np.array(MS), s_values=S_VALUES, **save)
    print(f"total time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    check() if len(sys.argv) > 1 and sys.argv[1] == "check" else run()
