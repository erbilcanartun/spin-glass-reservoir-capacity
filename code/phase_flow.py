"""The phases of the model from the flow of the coupling distribution.

Model: couplings J ~ N(J0, 1), K = J / T, d = 3, b = 2 hierarchical lattice, pool method. The sign
J0 -> -J0 does not matter after the first step (K' depends on products of two couplings), so J0 >= 0.
The flow of the distribution of K ends in one of three sinks:
    paramagnet (P):   K -> 0;
    spin glass (SG):  width of K -> infinity, mean / width -> 0;
    ferromagnet (F):  mean of K -> infinity, mean / width -> infinity.
A flow is assigned to a sink at the first generation where
    P:  <K^2>^(1/2) < 1e-3;     SG:  std > 30 and |mean| / std < 0.1;     F:  mean > 30 and mean / std > 8.
(At the SG-F boundary mean / std stays near 0.65 for many generations before it leaves to 0 or to
infinity; both thresholds on mean / std are far from that value.)

No capacity is measured here. The script produces the phase labels and boundaries that the capacities
of phase_crossing_statistics.py and phase_capacity.py are read against:
 (1) Labels. For every grid point (T0, J0) the sink at the three temperatures T0 (1 - eps), T0,
     T0 (1 + eps) of the input window (eps = 0.1), pool P = 2^20, two seeds, at most 300 generations.
     A point is labelled P, SG or F if all six flows end in that sink; otherwise "mixed" (the window
     straddles a boundary, the seeds disagree, or no sink within 300 generations). n_sink of a point
     is the largest of the six generations at which the sink was reached.
 (2) Boundaries, for the figure: for fixed T the J0 at which the ferromagnet starts, for fixed J0 the
     T at which the spin glass ends; bisection, 12 steps, the same pool size, two seeds.

Grid: T0 = 0.1 .. 1.5 (spacing 0.1) x J0 = 0 .. 1.0 (spacing 0.1), 165 points, and a transect of 6 further
points across the SG-F boundary at T0 = 0.5 (J0 = 0.62 .. 0.68), used for a figure panel only.
Seeds [40, seed, 10^6 T, 10^6 J0], seed = 0, 1 (labels) and [40, 7 + seed, ...] (bisections).
Arrays: ../results/phase_flow.npz.

Run from code/ (about 11 minutes with eight worker processes):
    python phase_flow.py | tee ../results/phase_flow_log.txt
A reduced run for checking the code (9 points, pool 2^18, seeds shifted by 500, output to another folder):
    python phase_flow.py dry <output folder>
"""
import sys
import time
from multiprocessing import Pool
import numpy as np
import hsg

DRY = len(sys.argv) > 2 and sys.argv[1] == "dry"
OUT = sys.argv[2] if DRY else "../results"
SEED_SHIFT = 500 if DRY else 0
EPS = 0.1
TS = np.round(np.arange(0.1, 1.51, 0.1), 2)
JS = np.round(np.arange(0.0, 1.01, 0.1), 2)
TRANSECT = [(0.5, j) for j in (0.62, 0.64, 0.65, 0.66, 0.67, 0.68)]
if DRY:
    POINTS = [(0.3, 0.0), (0.3, 0.6), (0.5, 0.0), (0.6, 0.6), (0.8, 0.0), (1.0, 0.0), (1.0, 0.5), (0.5, 0.7), (0.5, 0.65)]
else:
    POINTS = [(float(T), float(J)) for T in TS for J in JS] + TRANSECT
N_MAIN = len(POINTS) if DRY else len(TS) * len(JS)
P = 1 << 18 if DRY else 1 << 20
SEEDS = (0, 1)
GMAX, NREC = 300, 20
NAMES = ("mixed", "P", "SG", "F")
BIS_T = np.round(np.arange(0.1, 1.71, 0.1), 2)                    # ferromagnetic boundary at these T
BIS_J = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.62, 0.64])   # upper end of the spin glass at these J0
WORKERS = 8


def sink(m, s):
    if np.hypot(m, s) < 1e-3:
        return 1
    if s > 30.0 and abs(m) / s < 0.1:
        return 2
    if m > 30.0 and m > 8.0 * s:
        return 3
    return 0


def flow(args):
    """Returns (label, generation of the sink, history of (mean, std) for generations 1..nrec)."""
    T, J0, seed, nrec = args
    r = np.random.default_rng([40 + SEED_SHIFT, seed, int(round(T * 1e6)), int(round(J0 * 1e6))])
    K = (J0 + r.standard_normal(P)) / T
    hist = np.zeros((nrec, 2)); lab, n_sink = 0, 0
    for g in range(1, GMAX + 1):
        K = hsg.combine(K[r.integers(0, P, (P, 4, 2))])
        m, s = float(K.mean()), float(K.std())
        if g <= nrec:
            hist[g - 1] = m, s
        if lab == 0:
            lab = sink(m, s)
            n_sink = g if lab else 0
        if lab and g >= nrec:
            break
    return lab, n_sink, hist


def boundary(args):
    """Bisection. kind 'F': at fixed T, J0 in [0.45, 0.95], ferromagnet above. kind 'SG': at fixed J0,
    T in [0.5, 2.0], spin glass below. Returns (lo, hi, label on the far side of the spin glass /
    below the ferromagnet); (nan, nan, .) if the bracket is not valid."""
    kind, fixed, seed = args
    lo, hi = (0.45, 0.95) if kind == "F" else (0.5, 2.0)
    lab = (lambda v: flow((fixed, v, 7 + seed, 0))[0]) if kind == "F" else (lambda v: flow((v, fixed, 7 + seed, 0))[0])
    inside = 3 if kind == "F" else 2
    a, b = lab(lo), lab(hi)
    if kind == "F" and not (a != 3 and b == 3) or kind == "SG" and not (a == 2 and b != 2):
        return np.nan, np.nan, 0
    other = a if kind == "F" else b
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        c = lab(mid)
        if c == 0:
            break
        if kind == "F":
            lo, hi, other = (lo, mid, other) if c == inside else (mid, hi, c)
        else:
            lo, hi, other = (mid, hi, other) if c == inside else (lo, mid, c)
    return lo, hi, other


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    fac = (1.0 - EPS, 1.0, 1.0 + EPS)
    tasks = [(T * f, J, seed, NREC) for (T, J) in POINTS for f in fac for seed in SEEDS]
    btasks = [("F", float(T), seed) for T in BIS_T for seed in SEEDS] + [("SG", float(J), seed) for J in BIS_J for seed in SEEDS]
    if DRY:
        btasks = btasks[:4] + btasks[-4:]
    with Pool(WORKERS) as mp:
        res = mp.map(flow, tasks, chunksize=1)
        print(f"pool P = {P}: {len(tasks)} flows for the labels done [{time.time() - t0:.0f} s]", flush=True)
        bres = mp.map(boundary, btasks, chunksize=1)
    print(f"{len(btasks)} bisections done [{time.time() - t0:.0f} s]", flush=True)
    npnt = len(POINTS)
    lab6 = np.array([r[0] for r in res]).reshape(npnt, 3, len(SEEDS))
    sink6 = np.array([r[1] for r in res]).reshape(npnt, 3, len(SEEDS))
    hist = np.array([r[2] for r in res]).reshape(npnt, 3, len(SEEDS), NREC, 2)
    label = np.where(np.all(lab6 == lab6[:, :1, :1], axis=(1, 2)), lab6[:, 0, 0], 0)
    n_sink = sink6.max(axis=(1, 2))
    undecided = int(np.sum(lab6 == 0)); disagree = int(np.sum(lab6[:, :, 0] != lab6[:, :, 1]))
    print(f"flows without a sink within {GMAX} generations: {undecided}; (point, temperature) pairs where the two seeds disagree: {disagree}")
    print("\nlabels of the points (letter) and n_sink; m = mixed. Rows: J0 from high to low; columns: T0")
    if not DRY:
        print("J0\\T0 " + " ".join(f"{T:5.1f}" for T in TS))
        for j in range(len(JS) - 1, -1, -1):
            row = f"{JS[j]:4.1f}  "
            for i in range(len(TS)):
                p = i * len(JS) + j
                row += f" {('m', 'P', 'S', 'F')[label[p]]}{n_sink[p]:<4d}"
            print(row)
    for p in (range(npnt) if DRY else range(N_MAIN, npnt)):
        print(f"  point T0 = {POINTS[p][0]}, J0 = {POINTS[p][1]}: {NAMES[label[p]]}, n_sink {n_sink[p]},"
              f" sinks at the three temperatures (seed 0 / seed 1): {[NAMES[a] + '/' + NAMES[b] for a, b in lab6[p]]}")
    print("\nnumber of points by label (main grid):", {NAMES[c]: int(np.sum(label[:N_MAIN] == c)) for c in range(4)})
    print("mixed points (main grid):", [POINTS[p] for p in range(N_MAIN) if label[p] == 0])
    print("\nboundaries by bisection (interval per seed, and the phase on the other side)")
    bT, bJ = [], []
    for (kind, fixed, seed), (lo, hi, other) in zip(btasks, bres):
        (bT if kind == "F" else bJ).append((fixed, seed, lo, hi, other))
        what = f"T = {fixed:4.2f}: ferromagnet for J0 above" if kind == "F" else f"J0 = {fixed:4.2f}: spin glass for T below"
        print(f"  {what} [{lo:.4f}, {hi:.4f}] (seed {seed}); other side: {NAMES[other] if other else 'undecided'}")
    np.savez_compressed(f"{OUT}/phase_flow.npz", points=np.array(POINTS), n_main=N_MAIN, eps=EPS, TS=TS, JS=JS,
                        label=label, n_sink=n_sink, lab6=lab6, sink6=sink6, hist=hist.astype(np.float32),
                        bound_F=np.array(bT, dtype=float), bound_SG=np.array(bJ, dtype=float))
    print(f"total time {time.time() - t0:.0f} s")
