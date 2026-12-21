"""Capacity over the phase diagram.

Setting. J ~ N(J0, 1), input x uniform in [-1, 1] sets the temperature T = T0 (1 + eps x), eps = 0.1.
Features f_i = tanh K_i^(n)(T) of the pool, read-out noise s, capacity C = tr[S (S + s^2)^-1],
no temperature noise. Points (T0, J0), labels (P, SG, F, mixed) and n_sink come
from phase_flow.py (flow of the coupling distribution; no capacity enters there).

Measured: pool P = 32768, grid of N = 1024 inputs, generations 1..20, M = 64 and 256 from the first
1024 pool members (16 and 4 blocks), s = 0.05 .. 0.8, seeds [42, point index, P, seed]: two seeds at
the points labelled SG or mixed, one seed (seed 0) at the points labelled P or F (to save time; no
standard error is needed there).
(M = 1024 is left out: with N = 1024 inputs the capacity cannot exceed 1023.)
Predicted (nothing fitted), at the SG points only: step-resolved formula,
hsg.CrossingSpectrum.capacity_steps (centre=False), fed with the density of couplings at zero and the
slopes there measured at the same point (T0, J0) by phase_crossing_statistics.py (other pool, other
seeds), and with the sign kernel measured by crossing_statistics.py at T0 = 0.3, J0 = 0 (generation 14
for n < 14). Using that one kernel at all points is the assumption that the statistics of the sign
changes belong to the spin-glass sink. The same formula with Poisson sign changes is printed alongside.

Comparisons, on the main grid only (165 points; the 6 transect points are for a figure):
 (1) Second pools. At (T0, J0) = (0.3, 0) and (0.5, 0), generations 1..20, M = 64 and 256, all s:
     the capacities against the stored values of capacity_second_pools.py (grid 8192, 3 other seeds),
     on the settings with Z <= 1024/20 and capacity >= 5 there: mean signed relative difference and
     fraction of settings outside max(4 %, 3 combined s.e.); agreement means a mean within 1.5 % and
     at most 5 % outside.
 (2) Growth in the spin glass. At every point labelled SG, the capacity at M = 256, s = 0.4 (mean of
     the seeds): (a) does it increase at every step n -> n+1 for n = 10..19, and (b) is C_20 >= 3 C_12.
 (3) Loss of capacity beyond the sink outside the spin glass. At every point labelled P or F with
     n_sink + 2 <= 20: the capacity at M = 256, s = 0.2 at every generation n >= n_sink + 2, against
     0.05. (This follows from the variance bound (5); the two independent computations, flow and
     capacity, are compared here.) Points with n_sink + 2 > 20 are listed separately.
 (4) Crossing prediction over the spin-glass phase. Domain: points labelled SG; generations with
     s_n(T0) >= 10 and Z <= N/20 (both from phase_crossing_statistics.py); measured C >= 10; M = 64,
     256, all s. Band of agreement as in capacity_second_pools.py: |C_meas - C_pred| <= max(6 % of
     C_meas, 2 s.e., 0.5) at every setting, and an r.m.s. relative deviation of at most 4 %.
 (5) Variance bound (holds for any features; a check of the code): every measured capacity is
     <= sum_i min(<f_i^2>, <(1 - f_i)^2>, <(1 + f_i)^2>) / s^2, the sum over the M features of the
     block and the averages over the inputs.
The summary states whether the capacity grows in the spin-glass phase and vanishes beyond the sink
outside it ((2) and (3)), and whether the crossing prediction lies within its band over the phase (4).
Also printed: the largest capacity reached at any generation at P and F points; mixed points; the
formula outside its domain, by s_n; the Poisson variant; where in the spin-glass phase the capacity at
fixed generation is largest. Arrays: ../results/phase_capacity.npz.

Run from code/ after phase_flow.py, phase_crossing_statistics.py and crossing_statistics.py
(about 40 minutes with ten worker processes):
    python phase_capacity.py | tee ../results/phase_capacity_log.txt
A reduced run for checking the code (reads and writes the output folder given to the two earlier scripts):
    python phase_capacity.py dry <output folder>
"""
import time
from multiprocessing import Pool
import numpy as np
import hsg
import phase_flow as phases

DEPTH, N, P = 20, 1024, 32768
MS = (64, 256)
MMAX = 1024
S_VALUES = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
SEEDS = (0, 1)
NMIN = 20
WORKERS = 10
X = -1.0 + (2.0 * np.arange(N) + 1.0) / N
KERNEL = "../results/crossing_statistics.npz"
SECOND_POOLS = "../results/capacity_second_pools.npz"


def cap_task(args):
    ip, seed = args
    T0, J0 = phases.POINTS[ip]
    S = np.zeros((DEPTH, MMAX, MMAX)); m1 = np.zeros((DEPTH, MMAX)); cross = np.zeros((DEPTH, MMAX))
    last = [None] * DEPTH

    def visit(g, i, K):
        f = np.tanh(K[:, :MMAX])
        S[g - 1] += f.T @ f; m1[g - 1] += f.sum(axis=0)
        sg = np.signbit(K[:, :MMAX])
        if last[g - 1] is not None:
            cross[g - 1] += sg[0] != last[g - 1]
        cross[g - 1] += np.sum(sg[1:] != sg[:-1], axis=0)
        last[g - 1] = sg[-1].copy()

    hsg.pool_columns([42 + phases.SEED_SHIFT, ip, P, seed], P, DEPTH, T0 * (1.0 + phases.EPS * X), visit, max(1, 1_000_000 // P), J0=J0)
    caps = np.zeros((DEPTH, len(MS), len(S_VALUES))); bound = np.zeros_like(caps)
    for g in range(DEPTH):
        cov = S[g] / N - np.outer(m1[g] / N, m1[g] / N)
        q = np.diag(S[g]) / N; mu = m1[g] / N                        # <f^2>, <f> per feature
        vb = np.minimum(q, np.minimum(q - 2.0 * mu + 1.0, q + 2.0 * mu + 1.0))   # min(<f^2>, <(1 - f)^2>, <(1 + f)^2>)
        for iM, M in enumerate(MS):
            c = np.zeros(len(S_VALUES)); b = np.zeros(len(S_VALUES))
            for j in range(MMAX // M):
                sl = slice(j * M, (j + 1) * M)
                ev = np.maximum(np.linalg.eigvalsh(cov[sl, sl]), 0.0)
                c += [np.sum(ev / (ev + s * s)) for s in S_VALUES]
                b += vb[sl].sum() / S_VALUES ** 2
            caps[g, iM] = c / (MMAX // M); bound[g, iM] = b / (MMAX // M)
    return caps, bound, cross.mean(axis=1)


def predict_task(args):
    """Capacity from the zero statistics of point ip at generation index g; NaN where the statistics are missing."""
    ip, g = args
    A = np.load(f"{phases.OUT}/phase_crossing_statistics.npz"); B = np.load(KERNEL)
    out = np.full((2, len(MS), len(S_VALUES)), np.nan)
    if np.any(A["nnear"][ip, :, g] < NMIN) or A["Z"][ip, g] > N / 5:   # no statistics, or far beyond the domain Z <= N/20
        return out
    xg, wg, eps = A["xg"], A["wg"], phases.EPS
    pK0 = A["pK0"][ip].mean(axis=0)[g]; quant = A["quant"][ip, g]
    nu0 = (B["pK0"] * B["absa"]).mean(axis=0)[:, 3]; flip = B["flip"].mean(axis=0)
    gk = max(g, 13)
    kern = (nu0[gk] * B["deltas"], 1.0 - 2.0 * flip[gk])
    nodes = [(wg[m], 0.5, pK0[m], quant[m] * eps / (1.0 + eps * xg[m])) for m in range(7)]
    for iv, sp in enumerate((hsg.CrossingSpectrum(nodes, kernel=kern), hsg.CrossingSpectrum(nodes))):
        for iM, M in enumerate(MS):
            for i_s, s in enumerate(S_VALUES):
                out[iv, iM, i_s] = sp.capacity_steps(M, s, centre=False)
    return out


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=2, suppress=True, linewidth=220)
    F = np.load(f"{phases.OUT}/phase_flow.npz"); A = np.load(f"{phases.OUT}/phase_crossing_statistics.npz")
    pts = [(float(a), float(b)) for a, b in F["points"]]
    assert np.allclose(F["points"], np.array(phases.POINTS)) and np.allclose(A["points"], np.array(phases.POINTS))
    label, n_sink, n_main = F["label"], F["n_sink"], int(F["n_main"])
    npnt = len(pts)
    tasks = [(ip, seed) for ip in range(npnt) for seed in SEEDS if seed == 0 or label[ip] in (0, 2)]
    need = [ip for ip in range(npnt) if label[ip] == 2]                          # predictions at the SG points only
    ptasks = [(ip, g) for ip in need for g in range(DEPTH)]
    with Pool(WORKERS) as mp:
        res = mp.map(cap_task, tasks, chunksize=1)
        print(f"features and capacities done [{time.time() - t0:.0f} s]", flush=True)
        pres = dict(zip(ptasks, mp.map(predict_task, ptasks, chunksize=4)))
    print(f"predictions done [{time.time() - t0:.0f} s]", flush=True)
    raw = np.full((npnt, len(SEEDS), DEPTH, len(MS), len(S_VALUES)), np.nan); bnd = np.full(raw.shape, np.nan)
    zg = np.full((npnt, len(SEEDS), DEPTH), np.nan)
    for (ip, seed), r in zip(tasks, res):
        raw[ip, seed], bnd[ip, seed], zg[ip, seed] = r
    zgrid = np.nanmean(zg, axis=1)
    two = ~np.isnan(raw[:, 1, 0, 0, 0])                                           # points with two seeds
    meas = np.nanmean(raw, axis=1)                                                # (point, gen, M, s)
    se = np.zeros_like(meas); se[two] = raw[two].std(axis=1, ddof=1) / np.sqrt(len(SEEDS))
    pred = np.full((2, npnt, DEPTH, len(MS), len(S_VALUES)), np.nan)
    for (ip, g), o in pres.items():
        pred[:, ip, g] = o
    s_n = A["s"].mean(axis=1)[:, :, 3]                                            # (point, gen) at T0
    ZKR = A["Z"]
    names = phases.NAMES
    iM2, i02, i04 = 1, 2, 3                                                       # M = 256; s = 0.2; s = 0.4
    holds = {}

    print("\nper point: label, n_sink | capacity at M = 256, s = 0.2 for n = 4, 8, 12, 16, 20 | largest over n (at n)")
    for ip, (T0, J0) in enumerate(pts):
        c = meas[ip, :, iM2, i02]
        print(f"  T0 {T0:4.2f} J0 {J0:4.2f} {names[label[ip]]:5s} {n_sink[ip]:3d} | " + " ".join(f"{c[g]:7.2f}" for g in (3, 7, 11, 15, 19))
              + f" | {c.max():7.2f} ({int(np.argmax(c)) + 1})" + ("   [transect]" if ip >= n_main else ""))

    # ---- capacities on the second pools
    if True:
        R = np.load(SECOND_POOLS); d_all, o_all = [], []
        for T0 in (0.3, 0.5):
            if (T0, 0.0) not in pts:
                continue
            ip = pts.index((T0, 0.0)); tag = f"T{T0:g}"
            old, old_se = R[f"meas_{tag}"][1, :DEPTH, :2], R[f"se_{tag}"][1, :DEPTH, :2]
            dom = (R[f"Z_{tag}"][1, :DEPTH] <= N / 20)[:, None, None] & (old >= 5.0)
            rel = (meas[ip] - old) / old
            out = np.abs(meas[ip] - old) > np.maximum(0.04 * old, 3.0 * np.sqrt(se[ip] ** 2 + old_se ** 2))
            d_all.append(rel[dom]); o_all.append(out[dom])
            print(f"\nsecond pools, T0 = {T0}: {int(dom.sum())} settings; mean signed relative difference {rel[dom].mean():+.4f}, r.m.s. {np.sqrt(np.mean(rel[dom] ** 2)):.4f},"
                  f" largest {np.max(np.abs(rel[dom])):.4f}, fraction outside max(4 %, 3 s.e.) {out[dom].mean():.4f}")
        if d_all:
            d = np.concatenate(d_all); o = np.concatenate(o_all)
            holds["second pools"] = bool(abs(d.mean()) <= 0.015 and o.mean() <= 0.05)
            print(f"second pools together: mean {d.mean():+.4f}, fraction outside {o.mean():.4f} ->",
                  "mean within 1.5 %, at most 5 % outside" if holds["second pools"] else "mean beyond 1.5 % or more than 5 % outside")

    # ---- growth in the spin glass
    sg = [ip for ip in range(n_main) if label[ip] == 2]
    bad = []
    for ip in sg:
        c = meas[ip, :, iM2, i04]
        a_ok = bool(np.all(np.diff(c[9:20]) > 0)); b_ok = bool(c[19] >= 3.0 * c[11])
        if not (a_ok and b_ok):
            bad.append((pts[ip], a_ok, b_ok, c[11], c[19]))
    ratios = np.array([meas[ip, 19, iM2, i04] / meas[ip, 11, iM2, i04] for ip in sg])
    holds["growth"] = len(bad) == 0 and len(sg) > 0
    print(f"\ngrowth: {len(sg)} points labelled SG; without (a) or (b): {len(bad)}; C_20 / C_12 from {ratios.min():.2f} to {ratios.max():.2f}"
          f" (median {np.median(ratios):.2f}); C_20 at M = 256, s = 0.4 from {min(meas[ip, 19, iM2, i04] for ip in sg):.1f}"
          f" to {max(meas[ip, 19, iM2, i04] for ip in sg):.1f} ->", "(a) and (b) at every SG point" if holds["growth"] else "not at every SG point")
    for b in bad:
        print("   without (a) or (b):", b)

    # ---- loss of capacity beyond the sink
    compared = too_late = nbad = 0; worst = 0.0; trans = {1: (0.0, None), 3: (0.0, None)}
    for ip in range(n_main):
        if label[ip] not in (1, 3):
            continue
        c = raw[ip, :, :, iM2, i02]                                               # (seed, gen)
        mx = float(meas[ip, :, iM2, i02].max())
        if mx > trans[label[ip]][0]:
            trans[label[ip]] = (mx, (pts[ip], int(np.argmax(meas[ip, :, iM2, i02])) + 1))
        g0 = n_sink[ip] + 2
        if g0 > DEPTH:
            too_late += 1
            print(f"   sink too late for the comparison (n_sink = {n_sink[ip]}): {pts[ip]} {names[label[ip]]}; capacity at n = 12, 16, 20: {meas[ip, [11, 15, 19], iM2, i02]}")
            continue
        compared += 1; w = float(np.nanmax(c[:, g0 - 1:])); worst = max(worst, w)
        if w > 0.05:
            nbad += 1; print(f"   above 0.05: {pts[ip]} {names[label[ip]]}, n_sink {n_sink[ip]}, largest capacity from generation {g0}: {w:.4f}")
    holds["loss beyond the sink"] = nbad == 0 and compared > 0
    print(f"loss beyond the sink: points labelled P or F: {compared + too_late}; compared {compared}, sink too late {too_late}; above 0.05: {nbad};"
          f" largest capacity beyond the sink {worst:.2e} ->", "at most 0.05 at every compared point" if holds["loss beyond the sink"] else "above 0.05 at some points")
    print(f"   largest capacity at any generation (M = 256, s = 0.2): P points {trans[1][0]:.2f} at {trans[1][1]},"
          f" F points {trans[3][0]:.2f} at {trans[3][1]}; SG points at n = 20: from {min(meas[ip, 19, iM2, i02] for ip in sg):.1f}"
          f" to {max(meas[ip, 19, iM2, i02] for ip in sg):.1f}")
    print("   mixed points (window straddles a boundary), capacity at M = 256, s = 0.2 for n = 12, 16, 20:")
    for ip in range(n_main):
        if label[ip] == 0:
            print(f"     {pts[ip]}: {meas[ip, [11, 15, 19], iM2, i02]}")

    # ---- crossing prediction
    issg = np.zeros(npnt, dtype=bool); issg[sg] = True
    base = (ZKR[:, :DEPTH] <= N / 20)[:, :, None, None] & (meas >= 10.0) & issg[:, None, None, None] & np.isfinite(pred[0])
    dom = base & (s_n >= 10.0)[:, :, None, None]
    for iv, nm in enumerate(("measured sign kernel", "Poisson sign changes")):
        dev = meas - pred[iv]; tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5); rel = dev / meas
        nb = int((np.abs(dev)[dom] > tol[dom]).sum()); rms = float(np.sqrt(np.mean(rel[dom] ** 2))) if dom.any() else np.nan
        print(f"\ncrossing prediction, {nm}: {int(dom.sum())} settings in the domain at {int(np.any(dom, axis=(1, 2, 3)).sum())} grid points; outside the band {nb};"
              f" r.m.s. relative deviation {rms:.4f}; mean signed {np.mean(rel[dom]):+.4f}; largest {np.max(np.abs(rel[dom])):.4f}")
        if iv == 0:
            holds["crossing prediction"] = bool(nb == 0 and rms <= 0.04 and dom.any())
            print("crossing prediction, measured sign kernel ->",
                  "every setting within the band, r.m.s. at most 4 %" if holds["crossing prediction"] else "not every setting within the band, or r.m.s. above 4 %")
            print("   r.m.s. relative deviation by s:", [round(float(np.sqrt(np.mean(rel[..., i][dom[..., i]] ** 2))), 4) for i in range(len(S_VALUES))],
                  " by M:", [round(float(np.sqrt(np.mean(rel[:, :, i][dom[:, :, i]] ** 2))), 4) for i in range(len(MS))])
            print("   by grid point (T0, J0): number of domain points, mean signed, r.m.s., largest")
            for ip in sg:
                if dom[ip].any():
                    r_ = rel[ip][dom[ip]]
                    print(f"     {pts[ip]}: {r_.size:4d} {r_.mean():+.4f} {np.sqrt(np.mean(r_ ** 2)):.4f} {np.max(np.abs(r_)):.4f}")
            for ip, g, iM, i_s in np.argwhere(dom & (np.abs(dev) > tol))[:60]:
                print(f"   outside: {pts[ip]}, n {g + 1}, M {MS[iM]}, s {S_VALUES[i_s]}: measured {meas[ip, g, iM, i_s]:.2f} ± {se[ip, g, iM, i_s]:.2f},"
                      f" predicted {pred[0, ip, g, iM, i_s]:.2f} (s_n {s_n[ip, g]:.1f}, Z {ZKR[ip, g]:.2f})")
            print("   outside the domain (SG points, Z <= N/20, C >= 10), by s_n(T0):")
            for lo, hi in ((1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 10.0)):
                sel = base & ((s_n >= lo) & (s_n < hi))[:, :, None, None]
                if sel.any():
                    print(f"     {lo:4.1f} <= s_n < {hi:4.1f}: {int(sel.sum()):5d} points, mean signed {rel[sel].mean():+.4f}, r.m.s. {np.sqrt(np.mean(rel[sel] ** 2)):.4f},"
                          f" largest {np.max(np.abs(rel[sel])):.4f}, outside the band {int((np.abs(dev)[sel] > tol[sel]).sum())}")

    # ---- variance bound
    have = ~np.isnan(raw)
    viol = int(np.sum(raw[have] > bnd[have] * (1.0 + 1e-9) + 1e-12))
    holds["variance bound"] = viol == 0
    print(f"\nvariance bound: capacities above sum_i min(<f_i^2>, <(1 - f_i)^2>, <(1 + f_i)^2>) / s^2: {viol} of {int(have.sum())} ->", "bound holds" if holds["variance bound"] else "bound exceeded")

    # ---- where the capacity is largest
    print("\nlargest capacity over the SG points at fixed generation (M = 256, s = 0.2), its location, and the range over SG points")
    for g in (7, 11, 15, 19):
        c = np.array([meas[ip, g, iM2, i02] for ip in sg]); k = int(np.argmax(c))
        print(f"   n = {g + 1:2d}: largest {c.max():7.2f} at {pts[sg[k]]}; smallest {c.min():7.2f} at {pts[sg[int(np.argmin(c))]]}; median {np.median(c):7.2f}")
    print("   sign changes per feature (Kac-Rice) at n = 16 on the SG points: from"
          f" {min(ZKR[ip, 15] for ip in sg):.2f} at {pts[min(sg, key=lambda i: ZKR[i, 15])]} to {max(ZKR[ip, 15] for ip in sg):.2f} at {pts[max(sg, key=lambda i: ZKR[i, 15])]}")
    print("   log2 growth of the number of sign changes per generation, mean over n = 14..19, on the SG points: from"
          f" {min(np.log2(ZKR[ip, 19] / ZKR[ip, 13]) / 6 for ip in sg):.3f} to {max(np.log2(ZKR[ip, 19] / ZKR[ip, 13]) / 6 for ip in sg):.3f}")

    print("\nsummary:", " | ".join(f"{k}: {'yes' if v else 'no'}" for k, v in holds.items()),
          "| growth in the phase and loss beyond the sink:", "yes" if holds.get("growth") and holds.get("loss beyond the sink") else "no",
          "| crossing prediction within its band over the phase:", "yes" if holds.get("crossing prediction") else "no")
    np.savez_compressed(f"{phases.OUT}/phase_capacity.npz", points=np.array(pts), n_main=n_main, label=label, n_sink=n_sink, Ms=np.array(MS),
                        s_values=S_VALUES, N=N, meas=meas, se=se, raw=raw, bound=bnd, zgrid=zgrid, pred=pred[0], pred_poisson=pred[1],
                        domain=dom, s_n=s_n, Z=ZKR[:, :DEPTH])
    print(f"total time {time.time() - t0:.0f} s")
