"""Capacity of standard memoryless feature families of a scalar input, with and without input error.

The same capacity measure as for the spin-glass features is applied to reference families at equal
number of features M, read-out noise s and input error r, and the precision ceiling C_max(r) is
evaluated for them as well.

Families (all bounded by 1; baselines.py): random steps sign(x - c); random tanh features
tanh(w x + b), w, b uniform on [-g, g] (dial: gain g); random Fourier features cos(w x + phi),
w ~ N(0, Omega^2) (dial: Omega); a random tanh network of width 1024 (dial: depth; sigma_w = 2.5,
sigma_b = 0.3, a choice in its chaotic regime); Legendre polynomials in disjoint groups of M from
P_1..P_1024 of x / A (dial: A, the range on which they stay bounded; only r with 1 + 5 r <= A are
admissible because the actual input reaches 1 + 5 r). The polynomial rows average consecutive degree
blocks from degrees 1..1024. Spin glass: the measured values of input_error.py (input_error.npz:
T0 = 0.3, eps = 0.1 and 0.3, generations 7..24, pool 32768, 3 seeds, same grid).

Measurement as in input_error.py (population values on the grid, no sampling of the noise): grid of
N = 8192 inputs extended by 2048 points on each side, M = 64, 256, 1024 (disjoint blocks of the first
1024 features), s = 0.05 .. 0.8, r = 0 and 0.003, 0.01, 0.03, 0.1 (one error for all features,
"common"), C = tr[(Gp + s^2)^-1 B]. Seeds [52, family, dial, seed], 3 seeds.

Comparisons printed, each with its limit:
 bounds: for every family, dial, M, s and seed (and the seed means of the spin glass)
    (a) without input error, C <= mean over blocks of M v / (v + s^2), v the mean variance of the
        features of the block (concavity of m / (m + s^2); hence C <= M / (1 + s^2));
    (b) with a common input error, C <= sum of the M largest squared canonical correlations of
        intended and actual input (hsg.precision_spectrum) <= C_max(r);
    limit: no value above its bound by more than a relative 1e-9.
 ceiling: for r = 0.01, 0.03, 0.1 at M = 1024, s = 0.05, the largest seed-averaged capacity over the
    dial relative to C_max(r); limit 0.95 for the random Fourier features, random tanh features and
    random steps; the deep network and the polynomials are listed for comparison.
 random steps against the closed form (C + 1/2)^2 s^2 = M - C (baselines.steps_closed), without input
    error: limits 6 % for every (M, s) and 2 % where the formula gives C <= M / 4. The closed form is a
    few per cent high, most where C approaches M/2.
 random Fourier features against the occupancy formula (baselines.rff_occupancy), without input
    error: limits max(10 %, 1.0) for every (M, s) and Omega from 32 to 1024, and 4 % r.m.s. relative
    deviation. The formula is a local count: it is too low for Omega <= 8 (too few oscillations) and
    several per cent high where there is about one feature per function (M / Omega between 1 and 4).
Also printed: capacity against the number of sign changes per feature for all families, and the
largest capacity over the dial.

Writes ../results/feature_families.npz. Run from this folder, after input_error.py (about 5 min with
8 worker processes):
    python feature_families.py | tee ../results/feature_families_log.txt
`python feature_families.py dry <folder>` runs a reduced configuration (other seeds, smaller grid,
no spin-glass comparison) for testing the code and writes to <folder>.
"""
import sys
import time
from multiprocessing import Pool
import numpy as np
import hsg
import baselines as bl

DRY = len(sys.argv) > 2 and sys.argv[1] == "dry"
OUT = sys.argv[2] if DRY else "../results"
N, PAD = (2048, 512) if DRY else (8192, 2048)
BASE = 552 if DRY else 52
SEEDS = (0, 1) if DRY else (0, 1, 2)
MS = (64, 256, 1024)
MMAX = 1024
S_VALUES = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
RS = (0.003, 0.01, 0.03, 0.1)
H = 2.0 / N
XG = -1.0 + (2.0 * np.arange(-PAD, N + PAD) + 1.0) / N
GAINS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
OMEGAS = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
DEPTHS = tuple(range(1, 17))
RANGES = (1.0, 1.015, 1.05, 1.15, 1.5)
DIALS = {"steps": (0,), "tanh": GAINS, "rff": OMEGAS, "deep": DEPTHS, "poly": RANGES}
FAMILY_INDEX = {"steps": 0, "tanh": 1, "rff": 2, "deep": 3, "poly": 4}
WORKERS = 8


def measure(Fg):
    """Capacities (r index 0 = no input error; M; s), sign changes per feature, bound (a) (M; s)."""
    nt = hsg.NoisyTemperature(Fg, PAD)
    Fi = nt.Fg[PAD:PAD + N]
    z = bl.sign_changes(Fi)
    Fi = Fi - Fi.mean(axis=0)
    S = Fi.T @ Fi / N
    caps = np.zeros((len(RS) + 1, len(MS), len(S_VALUES)))
    caps[0] = hsg.noise_capacity_blocks(S, S, MS, S_VALUES)[0]
    tb = np.zeros((len(MS), len(S_VALUES)))
    d = np.diag(S)
    for iM, M in enumerate(MS):
        v = d[:MMAX // M * M].reshape(-1, M).mean(axis=1)
        tb[iM] = np.mean(M * v[:, None] / (v[:, None] + S_VALUES[None, :] ** 2), axis=0)
    for ir, r in enumerate(RS):
        Gp, B = nt.moments(hsg.noise_weights(r, H))
        caps[ir + 1] = hsg.noise_capacity_blocks(Gp, B, MS, S_VALUES)[0]
    return caps, z, tb


def family_task(args):
    name, idial, seed = args
    rng = np.random.default_rng([BASE, FAMILY_INDEX[name], idial, seed])
    dial = DIALS[name][idial]
    if name == "steps":
        return [measure(bl.steps(rng, XG, MMAX))]
    if name == "tanh":
        return [measure(bl.random_tanh(rng, XG, MMAX, float(dial)))]
    if name == "rff":
        return [measure(bl.random_fourier(rng, XG, MMAX, float(dial)))]
    if name == "deep":                                               # one network, all depths
        acts = bl.deep_tanh(rng, XG, MMAX, DEPTHS)
        return [measure(acts[d]) for d in DEPTHS]
    inside = np.abs(XG) <= dial * (1.0 + 1e-12)                      # polynomials: no seed
    F = np.zeros((len(XG), MMAX))
    F[inside] = bl.legendre_features(XG[inside], MMAX, dial)
    caps, z, tb = measure(F)
    for ir, r in enumerate(RS):
        if 1.0 + 5.0 * r > dial + 1e-9:
            caps[ir + 1] = np.nan
    return [(caps, z, tb)]


def spectrum_task(r):
    return hsg.precision_spectrum(r, N)


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True, linewidth=220)
    tasks = [(name, i, s) for name in ("steps", "tanh", "rff") for i in range(len(DIALS[name])) for s in SEEDS]
    tasks += [("deep", 0, s) for s in SEEDS] + [("poly", i, 0) for i in range(len(RANGES))]
    with Pool(WORKERS) as mp:
        res = dict(zip(tasks, mp.imap(family_task, tasks, chunksize=1)))
        print(f"families done [{time.time() - t0:.0f} s]", flush=True)
    with Pool(2) as mp:
        spec = mp.map(spectrum_task, RS)
    print(f"spectra of the input error done [{time.time() - t0:.0f} s]", flush=True)
    bound = np.array([hsg.precision_bound(r, N) for r in RS])
    mbound = np.array([[e[:M].sum() for M in MS] for e in spec])                    # (r, M)
    print(f"grid {N} + 2 x {PAD}, seeds {SEEDS}; C_max(r) for r = {RS}: {np.round(bound, 3)}; sum of the spectrum: {np.round([e.sum() for e in spec], 3)}")
    print("sum of the M largest squared canonical correlations (rows r, columns M = 64, 256, 1024):\n", np.round(mbound, 2))

    # assemble: per family arrays (dial, seed, r, M, s)
    caps, zc, tbs = {}, {}, {}
    for name in ("steps", "tanh", "rff"):
        caps[name] = np.array([[res[name, i, s][0][0] for s in SEEDS] for i in range(len(DIALS[name]))])
        zc[name] = np.array([[res[name, i, s][0][1] for s in SEEDS] for i in range(len(DIALS[name]))]).mean(axis=1)
        tbs[name] = np.array([[res[name, i, s][0][2] for s in SEEDS] for i in range(len(DIALS[name]))])
    caps["deep"] = np.array([[res["deep", 0, s][i][0] for s in SEEDS] for i in range(len(DEPTHS))])
    zc["deep"] = np.array([[res["deep", 0, s][i][1] for s in SEEDS] for i in range(len(DEPTHS))]).mean(axis=1)
    tbs["deep"] = np.array([[res["deep", 0, s][i][2] for s in SEEDS] for i in range(len(DEPTHS))])
    caps["poly"] = np.array([[res["poly", i, 0][0][0]] for i in range(len(RANGES))])
    zc["poly"] = np.array([res["poly", i, 0][0][1] for i in range(len(RANGES))])
    tbs["poly"] = np.array([[res["poly", i, 0][0][2]] for i in range(len(RANGES))])
    mean = {k: v.mean(axis=1) for k, v in caps.items()}                             # (dial, r, M, s)

    sg = None
    if not DRY:
        G = np.load("../results/input_error.npz")
        assert tuple(G["Ms"]) == MS and np.allclose(G["s_values"], S_VALUES) and tuple(G["rs"]) == RS and int(G["N"]) == N
        sg = dict(meas=G["meas"][:, :, :, 0], Z=G["Z"], gens=G["gens"], eps=G["eps"])   # meas: (eps, gen, r, M, s)

    # ---- tables
    names = {"steps": "random steps", "tanh": "random tanh features (dial: gain)", "rff": "random Fourier features (dial: Omega)",
             "deep": "random tanh network, width 1024 (dial: depth)", "poly": "Legendre polynomials of x / A (dial: A)"}
    for name in ("steps", "tanh", "rff", "deep", "poly"):
        print(f"\n=== {names[name]}: dial, sign changes per feature | C without input error, M = 64, 256, 1024 at s = 0.05/0.2/0.8"
              f" | C / C_max(r) for r = {RS} at M = 1024, s = 0.05 ===")
        for i, dial in enumerate(DIALS[name]):
            m = mean[name][i]
            row = f"{dial:>7} {zc[name][i]:8.2f} |" + "".join("  " + "/".join(f"{m[0, iM, j]:.1f}" for j in (0, 2, 4)) for iM in range(3)) + " |"
            row += " " + " ".join(f"{m[ir + 1, 2, 0] / bound[ir]:.3f}" if np.isfinite(m[ir + 1, 2, 0]) else "  -  " for ir in range(len(RS)))
            print(row)
    if sg is not None:
        for ie, eps in enumerate(sg["eps"]):
            print(f"\n=== spin glass (input_error), eps = {eps}: generation, sign changes (Kac-Rice) | C without input error, M = 64, 256, 1024 at"
                  f" s = 0.05/0.2/0.8 | C / C_max(r) at M = 1024, s = 0.05 ===")
            for ig, n in enumerate(sg["gens"]):
                m = sg["meas"][ie, ig]
                print(f"{n:7d} {sg['Z'][ie, ig]:8.2f} |" + "".join("  " + "/".join(f"{m[0, iM, j]:.1f}" for j in (0, 2, 4)) for iM in range(3)) + " | "
                      + " ".join(f"{m[ir + 1, 2, 0] / bound[ir]:.3f}" for ir in range(len(RS))))
    within = {}

    # ---- bounds
    worst_a, worst_b, nval = -np.inf, -np.inf, 0
    for name in caps:
        c = caps[name]                                                              # (dial, seed, r, M, s)
        ea = c[:, :, 0] / tbs[name] - 1.0
        eb = c[:, :, 1:] / mbound[None, None, :, :, None] - 1.0
        worst_a = max(worst_a, float(np.nanmax(ea))); worst_b = max(worst_b, float(np.nanmax(eb))); nval += int(np.isfinite(c).sum())
    line = f"\nbounds, {nval} values of the baseline families: largest C / bound - 1: (a) no input error {worst_a:+.2e}, (b) common input error {worst_b:+.2e}"
    if sg is not None:
        m = sg["meas"]
        ea = float(np.max(m[:, :, 0] / (np.array(MS)[:, None] / (1.0 + S_VALUES[None, :] ** 2)) - 1.0))
        eb = float(np.max(m[:, :, 1:] / mbound[None, None, :, :, None] - 1.0))
        line += f"; spin glass (seed means of input_error, {m.size} values): (a) against M / (1 + s^2) {ea:+.2e}, (b) {eb:+.2e}"
        worst_a, worst_b = max(worst_a, ea), max(worst_b, eb)
    within["bounds"] = worst_a <= 1e-9 and worst_b <= 1e-9
    print(line, "->", "within the limit" if within["bounds"] else "outside the limit")

    # ---- ceiling
    ok2 = True
    print("\nceiling: largest capacity over the dial at M = 1024, s = 0.05, divided by C_max(r), r =", RS)
    for name in ("rff", "tanh", "steps", "deep", "poly"):
        top = np.nanmax(mean[name][:, 1:, 2, 0], axis=0) / bound
        at = [DIALS[name][int(np.nanargmax(mean[name][:, ir + 1, 2, 0]))] for ir in range(len(RS))]
        tested = name in ("rff", "tanh", "steps")
        good = bool(np.all(top[1:] >= 0.95))
        ok2 = ok2 and (good or not tested)
        print(f"   {names[name]:48s} {np.round(top, 4)} at dial {at}", ("-> " + ("within the limit" if good else "outside the limit")) if tested else "(for comparison)")
    if sg is not None:
        for ie, eps in enumerate(sg["eps"]):
            print(f"   spin glass, eps = {eps} (input_error)                {np.round(sg['meas'][ie, :, 1:, 2, 0].max(axis=0) / bound, 4)}")
    within["ceiling"] = ok2

    # ---- random steps against the closed form
    m = mean["steps"][0, 0]                                                         # (M, s)
    pred = np.array([[bl.steps_closed(M, s) for s in S_VALUES] for M in MS])
    rel = m / pred - 1.0
    small = pred <= np.array(MS)[:, None] / 4.0
    within["steps closed form"] = bool(np.all(np.abs(rel) <= 0.06) and np.all(np.abs(rel[small]) <= 0.02))
    print("\nrandom steps, measured / closed form - 1 (rows M, columns s):\n", np.round(rel, 4))
    print(f"   measured:\n{np.round(m, 2)}\n   closed form:\n{np.round(pred, 2)}")
    print(f"   largest |deviation| {np.abs(rel).max():.4f} (limit 0.06); where the formula gives C <= M/4 ({int(small.sum())} cases): {np.abs(rel[small]).max():.4f} (limit 0.02) ->",
          "within the limits" if within["steps closed form"] else "outside the limits")

    # ---- random Fourier features against the occupancy formula
    pr = np.array([[[bl.rff_occupancy(M, s, float(om)) for s in S_VALUES] for M in MS] for om in OMEGAS])   # (dial, M, s)
    m = mean["rff"][:, 0]
    dom = np.array([32 <= om <= 1024 for om in OMEGAS])
    bad = np.abs(m - pr) > np.maximum(0.10 * m, 1.0)
    rel = (m - pr) / m
    within["Fourier occupancy formula"] = not bool(bad[dom].any()) and float(np.sqrt(np.mean(rel[dom] ** 2))) <= 0.04
    print(f"\nrandom Fourier features against the occupancy formula, Omega = 32 .. 1024 ({int(dom.sum()) * m[0].size} values): outside max(10 %, 1.0):"
          f" {int(bad[dom].sum())}; r.m.s. relative deviation {np.sqrt(np.mean(rel[dom] ** 2)):.4f}, mean signed {np.mean(rel[dom]):+.4f},"
          f" largest {np.abs(rel[dom]).max():.4f} ->", "within the limits" if within["Fourier occupancy formula"] else "outside the limits")
    print("   relative deviation by Omega (largest over M and s):", {int(om): round(float(np.abs(rel[i]).max()), 3) for i, om in enumerate(OMEGAS)})

    # ---- capacity at matched number of sign changes, largest capacity over the dial
    if sg is not None:
        print("\ncapacity without input error at the same number of sign changes per feature Z (interpolated in log Z);"
              " spin glass eps = 0.1 | random Fourier | deep tanh network")
        for iM, i_s in ((1, 2), (2, 2), (2, 0)):
            print(f"   M = {MS[iM]}, s = {S_VALUES[i_s]}:")
            for Zt in (2, 5, 10, 20, 50, 100, 200):
                row = f"      Z = {Zt:4d}:"
                for zz, cc in ((sg["Z"][0], sg["meas"][0, :, 0, iM, i_s]), (zc["rff"], mean["rff"][:, 0, iM, i_s]), (zc["deep"], mean["deep"][:, 0, iM, i_s])):
                    row += f" {np.exp(np.interp(np.log(Zt), np.log(zz), np.log(cc))):8.1f}" if zz.min() <= Zt <= zz.max() else "        -"
                print(row)
        print("\nlargest capacity without input error over the dial; rows M = 64, 256, 1024; columns s =", S_VALUES)
        tops = {"M / (1 + s^2) (bound for bounded features)": np.array(MS)[:, None] / (1.0 + S_VALUES[None, :] ** 2),
                "spin glass, eps = 0.3, generation 24": sg["meas"][1, -1, 0], "spin glass, eps = 0.1, generation 24": sg["meas"][0, -1, 0]}
        for name in ("rff", "steps", "tanh", "deep", "poly"):
            tops[names[name]] = np.nanmax(mean[name][:, 0], axis=0)
        for k, v in tops.items():
            print(f"   {k}:\n{np.round(v, 1)}")
    print("\nsummary:", " | ".join(f"{k}: {'within' if v else 'outside'}" for k, v in within.items()))
    np.savez_compressed(f"{OUT}/feature_families.npz", Ms=np.array(MS), s_values=S_VALUES, rs=np.array(RS), N=N, bound=bound, mbound=mbound,
                        spectrum=np.array([e[:2048] for e in spec]), gains=np.array(GAINS), omegas=np.array(OMEGAS), depths=np.array(DEPTHS),
                        ranges=np.array(RANGES), **{f"cap_{k}": v for k, v in mean.items()}, **{f"z_{k}": v for k, v in zc.items()},
                        steps_closed=pred, rff_formula=pr)
    print(f"total time {time.time() - t0:.0f} s")
