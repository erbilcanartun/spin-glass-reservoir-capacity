"""Zero statistics of the couplings at every point of the phase diagram (input of the step-resolved
capacity formula, hsg.CrossingSpectrum).

For every point (T0, J0) of phase_flow.py, generations 1..20, at the 7 Gauss-Legendre nodes x_m of the
window T = T0 (1 + eps x), eps = 0.1, from the pair (T, T (1 + 1e-9)) (as in crossing_statistics.py):
    mean and s = <K^2>^(1/2) of the couplings;  q0 = <tanh^2 K>;
    pK0 = density of K at zero (members with |K| < 0.05 s);
    slopes a = dK/dlnT of those members (200 quantiles of |a| and their mean);
    number of such members (the slopes of a node are used only if it is at least 20).
From these, the number of sign changes per feature in the window (Kac-Rice), Z. Pool P = 2^18, two
seeds [41, point index, seed]. No capacity is measured here; phase_capacity.py uses these statistics.
Arrays: ../results/phase_crossing_statistics.npz.

Run from code/ (uses the grid of phase_flow.py but not its results; about 7 minutes with nine worker processes):
    python phase_crossing_statistics.py | tee ../results/phase_crossing_statistics_log.txt
A reduced run for checking the code (9 points, pool 2^16, output to another folder):
    python phase_crossing_statistics.py dry <output folder>
"""
import time
from multiprocessing import Pool
import numpy as np
import hsg
import phase_flow as phases

DEPTH = 20
P = 1 << 16 if phases.DRY else 1 << 18
SEEDS = (0, 1)
XG, WG = np.polynomial.legendre.leggauss(7)
D0 = 1e-9
NQ = 200
NMIN = 20
WORKERS = 9


def stats_task(args):
    ip, seed = args
    T0, J0 = phases.POINTS[ip]
    nodes = T0 * (1.0 + phases.EPS * XG)
    cols = np.ravel(np.column_stack([nodes, nodes * (1.0 + D0)]))
    out = dict(mean=np.zeros((DEPTH, 7)), s=np.zeros((DEPTH, 7)), q0=np.zeros((DEPTH, 7)), pK0=np.zeros((DEPTH, 7)),
               absa=np.zeros((DEPTH, 7)), nnear=np.zeros((DEPTH, 7)), quant=np.zeros((DEPTH, 7, NQ)))
    qs = (np.arange(NQ) + 0.5) / NQ

    def visit(g, i, K):
        for c in range(K.shape[0] // 2):
            m = i // 2 + c
            Ka, Kb = K[2 * c], K[2 * c + 1]
            s = np.sqrt(np.mean(Ka ** 2)); h = 0.05 * s
            out["mean"][g - 1, m] = Ka.mean(); out["s"][g - 1, m] = s
            if s < 1e-100:                                           # paramagnetic sink reached: K underflows
                continue
            near = np.abs(Ka) < h
            out["q0"][g - 1, m] = np.mean(np.tanh(Ka) ** 2)
            out["pK0"][g - 1, m] = near.mean() / (2 * h); out["nnear"][g - 1, m] = near.sum()
            if near.sum() >= NMIN:
                an = np.abs((Kb[near] - Ka[near]) / D0)
                out["absa"][g - 1, m] = an.mean(); out["quant"][g - 1, m] = np.quantile(an, qs)

    hsg.pool_columns([41 + phases.SEED_SHIFT, ip, seed], P, DEPTH, cols, visit, 4, J0=J0)
    return out


if __name__ == "__main__":
    t0 = time.time()
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    tasks = [(ip, seed) for ip in range(len(phases.POINTS)) for seed in SEEDS]
    with Pool(WORKERS) as mp:
        res = mp.map(stats_task, tasks, chunksize=1)
    R = {k: np.array([r[k] for r in res]).reshape(len(phases.POINTS), len(SEEDS), *res[0][k].shape) for k in res[0]}
    nu = R["pK0"] * R["absa"]                                        # crossing rate per unit lnT, (point, seed, gen, node)
    # sign changes per feature in the window: int dx nu eps / (1 + eps x), x in [-1, 1] (Gauss-Legendre)
    Z = phases.EPS * np.sum(WG[None, None, None, :] * nu / (1.0 + phases.EPS * XG), axis=3).mean(axis=1)
    print(f"pool P = {P}, {len(SEEDS)} seeds, {len(phases.POINTS)} points, generations 1..{DEPTH}   [{time.time() - t0:.0f} s]")
    print("\nper point: s_n at T0 for n = 4, 8, 12, 16, 20 | sign changes per feature in the window (Kac-Rice) at the same n |"
          " relative difference of the two seeds in the crossing rate at T0, n = 16")
    for ip, (T0, J0) in enumerate(phases.POINTS):
        s = R["s"][ip].mean(axis=0)[:, 3]
        d = nu[ip, :, 15, 3]
        rd = abs(d[0] - d[1]) / max(d.mean(), 1e-300) if d.mean() > 0 else np.nan
        print(f"  T0 {T0:4.2f} J0 {J0:4.2f} | " + " ".join(f"{s[g]:9.3g}" for g in (3, 7, 11, 15, 19)) + " | "
              + " ".join(f"{Z[ip, g]:9.3g}" for g in (3, 7, 11, 15, 19)) + f" | {rd:6.3f}")
    np.savez_compressed(f"{phases.OUT}/phase_crossing_statistics.npz", points=np.array(phases.POINTS), xg=XG, wg=WG, eps=phases.EPS,
                        mean=R["mean"], s=R["s"], q0=R["q0"], pK0=R["pK0"], absa=R["absa"], nnear=R["nnear"],
                        quant=R["quant"].mean(axis=1).astype(np.float32), Z=Z)
    print(f"total time {time.time() - t0:.0f} s")
