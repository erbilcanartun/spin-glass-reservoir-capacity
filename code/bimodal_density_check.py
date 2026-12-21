"""Sensitivity of the crossing rate to the strip width and of the direct sign count to the mesh, for the
two models with +-1 bonds (pmJ on the (2, 4) lattice, b3pmJ on the (3, 9) lattice) at their T0 from
../results/models_statistics.npz.

Pool P = 8192, three independent pools per model, seeds [94, model index, seed]; bonds and wiring are
identical across all temperatures of a pool. Window T = T0 (1 + eps x), eps = 0.1.
 strip   Kac-Rice crossing rate from the members with 0 < |K| < h, h = 0.025, 0.05, 0.10 times
         <K^2>^(1/2), slopes from the pair (T, T (1 + 1e-9)), integrated over the 7 Gauss-Legendre nodes
         of the window (sign changes per feature in the window); members exactly at zero are excluded.
 direct  sign changes per feature counted on a grid of 1024 intervals across the window, subsampled
         to 64, 128, 256, 512 and 1024 intervals; |K| below 64 machine epsilons of the r.m.s. coupling
         counts as zero, and only successive nonzero signs are compared.
Generations 1, 2, 4, 8, 12, 16, 18 (pmJ) and 1, 2, 4, 6, 8, 10, 12 (b3pmJ). Printed per generation:
seed means of both estimates, the range of the finest direct count across seeds, and the smallest
number of strip members over nodes and seeds.

Run from code/ (three worker processes):  python bimodal_density_check.py
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from hsg import pool_columns_g

P = 8192
EPS = .1
WIDTHS = np.array([.025, .05, .10])
INTERVALS = 1024
MESHES = (64, 128, 256, 512, 1024)
RESULTS = Path(__file__).resolve().parents[1] / "results"


def count(signs):
    """Compare successive nonzero signs; flat zero traces contribute zero."""
    last = np.zeros(signs.shape[1], dtype=np.int8)
    changes = 0
    for row in signs:
        valid = row != 0
        changes += np.count_nonzero(valid & (last != 0) & (row != last))
        last[valid] = row[valid]
    return changes / signs.shape[1]


def study(args):
    model, lattice, t0, seed, depths = args
    nodes, weights = np.polynomial.legendre.leggauss(7)
    temps = t0 * (1 + EPS*nodes)
    key = [94, model, seed]
    rates = {g: np.zeros(len(WIDTHS)) for g in depths}
    support = {g: np.full(len(WIDTHS), P) for g in depths}
    def strip(g, i, k):
        if g not in rates:
            return
        j = i // 2
        val, perturbed = k
        slopes = np.abs((perturbed-val)/1e-9) * EPS/(1+EPS*nodes[j])
        for iw, h in enumerate(WIDTHS*np.sqrt(np.mean(val**2))):
            near = (np.abs(val) < h) & (val != 0)
            support[g][iw] = min(support[g][iw], near.sum())
            rates[g][iw] += weights[j]*slopes[near].sum()/(2*h*P)
    pool_columns_g(key, P, max(depths), np.column_stack((temps, temps*(1+1e-9))).ravel(),
                   strip, 2, lattice, "bimodal")

    grid = t0*(1+EPS*np.linspace(-1, 1, INTERVALS+1))
    signs = {g: np.empty((len(grid),P), np.int8) for g in depths}
    def visit(g, i, k):
        if g in signs:
            tol = 64*np.finfo(float).eps*np.sqrt(np.mean(k*k, axis=1, keepdims=True))
            signs[g][i:i+len(k)] = np.where(np.abs(k)<=tol, 0, np.sign(k))
    pool_columns_g(key, P, max(depths), grid, visit, 8, lattice, "bimodal")
    rows = []
    for g in depths:
        direct = [count(signs[g][::INTERVALS//mesh]) for mesh in MESHES]
        rows.append((g, rates[g], direct, support[g]))
    return rows


if __name__ == "__main__":
    with np.load(RESULTS/"models_statistics.npz") as data:
        tasks = []
        for name, lat, depths in (("pmJ",(2,4),(1,2,4,8,12,16,18)), ("b3pmJ",(3,9),(1,2,4,6,8,10,12))):
            im = list(data["names"]).index(name)
            tasks.extend((im, lat, data["T0"][im], seed, depths) for seed in range(3))
    with ProcessPoolExecutor(3) as pool:
        runs = list(pool.map(study, tasks))
    print("P=8192, three independent pools [94,model,seed]. Counts per block in the 10% window.")
    print("n | strip 0.025,0.05,0.10 | direct (64,128,256,512,1024 intervals) | range across seeds (finest) | min strip counts across nodes and seeds")
    for start in (0,3):
        print("lattice, T0:",tasks[start][1:3])
        for group in zip(*runs[start:start+3]):
            n = group[0][0]
            rates = np.array([x[1] for x in group])
            hits = np.array([x[2] for x in group])
            support = np.min([x[3] for x in group],axis=0)
            print(n, np.round(rates.mean(axis=0),5), np.round(hits.mean(axis=0),5),
                  np.round([hits[:,-1].min(), hits[:,-1].max()],5), support)
