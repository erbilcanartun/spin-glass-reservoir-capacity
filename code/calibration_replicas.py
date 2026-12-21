"""Error budget of the comparison between the crossing prediction and the measured capacities:
additional measurement pools, per-pool calibrations and a matched pool-size snapshot.

Computed here:
 - measurement pools with seeds 3..5 in each T0 = 0.5 window (capacity_comparison.cap_task, seeds
   [91, 1, window index, 32768, seed]), so that every window has six pools (key extra_caps);
 - the four per-pool slope-quantile arrays of the calibration at each temperature (seeds [21, 0..3],
   pools of 2^20 couplings); their mean is checked against the stored pooled quantiles of
   crossing_statistics.npz and crossing_statistics_T0.5.npz;
 - the crossing prediction with all inputs taken from one calibration pool, for each of the four
   pools, on the stored domain of the main comparison (dom_printed_* of capacity_comparison.npz)
   (key predictions);
 - a matched snapshot for the comparison of pool sizes: mean number of sign changes on the grid
   and capacity on identical grids for P = 8192, 32768, 262144 at T0 = 0.3, n = 12, eps = 0.3,
   M = 256, s = 0.2, 512 midpoints, four independent pools at each size (seeds [301, P, seed])
   (key snapshots). This matched snapshot does not establish an asymptotic law in P.

Reads ../results/crossing_statistics.npz, crossing_statistics_T0.5.npz and capacity_comparison.npz.
Writes ../results/calibration_replicas.npz and calibration_quantiles_T0.3.npz,
calibration_quantiles_T0.5.npz (the four per-pool quantile arrays).

The arrays are evaluated in sampling_errors.py: a fixed-domain bootstrap that resamples four
complete calibration predictions (same draw at both temperatures) and six measurement pools
independently within each window; the r.m.s. relative deviation with its bootstrap s.e., also below
80 % of the ceiling (the bootstrap estimates the uncertainty of the average of four predictions);
that average against the prediction from averaged calibration inputs.

Run from this folder (after crossing_statistics.py for T0 = 0.3 and 0.5 and capacity_comparison.py):
    python calibration_replicas.py
Only progress lines are printed.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import numpy as np

import hsg
import capacity_comparison as comparison

RESULTS = Path("../results")
TEMPS = (0.3, 0.5)
SIZES = (8192, 32768, 262144)


def measure(task):
    window, seed = task
    caps, _, _ = comparison.cap_task((1, window, seed, comparison.N0))
    return caps


def calibrate(task):
    ir, seed = task
    with np.load(comparison.RUNS[ir]["kernel"]) as stored:
        temps = stored["node_T"]
        shape = stored["quant"].shape
        density = stored["pK0"][seed]
    quantiles = np.empty(shape)
    levels = (np.arange(shape[-1]) + 0.5) / shape[-1]
    def visit(gen, offset, coupling):
        for col in range(0, len(coupling), 2):
            node = (offset + col) // 2
            k = coupling[col]
            width = 0.05 * np.sqrt(np.mean(k**2))
            near = np.abs(k) < width
            np.testing.assert_allclose(near.mean() / (2 * width), density[gen-1, node], rtol=1e-12)
            slopes = (coupling[col+1, near] - k[near]) / 1e-9
            quantiles[gen-1, node] = np.quantile(np.abs(slopes), levels)
    pairs = np.column_stack([temps, temps * (1 + 1e-9)])
    hsg.pool_columns([21, seed], 2**20, shape[0], pairs.ravel(), visit, 4)
    return quantiles


def snapshot(task):
    size, seed = task
    grid = -1 + (2 * np.arange(512) + 1) / 512
    features = np.empty((512, 1024))
    signs = np.empty(features.shape, dtype=bool)
    def visit(gen, offset, k):
        if gen == 12:
            rows = slice(offset, offset + len(k))
            features[rows] = np.tanh(k[:, :1024])
            signs[rows] = np.signbit(k[:, :1024])
    hsg.pool_columns([301, size, seed], size, 12, 0.3 * (1 + 0.3 * grid), visit,
                     max(1, 524288 // size))
    count = np.count_nonzero(signs[1:] != signs[:-1], axis=0).mean()
    capacity = np.mean([hsg.noisy_capacity(block, [0.2])[0] for block in np.hsplit(features, 4)])
    return count, capacity


def predict(task):
    ir, seed, quantile_file = task
    tag = f"T{TEMPS[ir]}"
    with np.load(comparison.RUNS[ir]["kernel"]) as a, np.load(RESULTS / "capacity_comparison.npz") as ref:
        p = a["pK0"][seed]
        rate = p[:, 3] * a["absa"][seed, :, 3]
        flip = a["flip"][seed]
        x, weights, deltas = a["xg"], a["wg"], a["deltas"]
        quant = np.load(quantile_file)
        domain = ref[f"dom_printed_{tag}"]
        prediction = np.full(domain.shape, np.nan)
        for ie, gen in np.argwhere(domain.any(axis=(2, 3))):
            eps = comparison.EPS[ie]
            nodes = [(w, 0.5, p[gen, 7*ie+m], quant[gen, 7*ie+m] * eps / (1 + eps*x[m]))
                     for m, w in enumerate(weights)]
            gk = max(gen, 13)
            sp = hsg.CrossingSpectrum(nodes, kernel=(rate[gk] * deltas, 1 - 2*flip[gk]))
            for im, js in np.argwhere(domain[ie, gen]):
                prediction[ie, gen, im, js] = sp.capacity_steps(comparison.MS[im], comparison.S_VALUES[js], centre=False)
    return prediction


def run():
    with ProcessPoolExecutor(4) as workers:
        tasks = [(ir, r) for ir in range(2) for r in range(4)]
        with TemporaryDirectory() as tmp:
            inputs = []
            for task, q in zip(tasks, workers.map(calibrate, tasks)):
                path = Path(tmp) / f"q{task[0]}_{task[1]}.npy"
                np.save(path, q)
                inputs.append((*task, path))
            for ir, temp in enumerate(TEMPS):
                q = np.stack([np.load(path) for t, _, path in inputs if t == ir])
                with np.load(comparison.RUNS[ir]["kernel"]) as a:
                    np.testing.assert_array_equal(q.mean(axis=0).astype("f4"), a["quant"])
                np.savez_compressed(RESULTS / f"calibration_quantiles_T{temp}.npz", quant=q)
            predictions = np.array(list(workers.map(predict, inputs))).reshape(2, 4, 3, 24, 3, 5)
        print("calibrations and predictions complete", flush=True)
        sizes = np.array(list(workers.map(snapshot, [(p,r) for p in SIZES for r in range(4)]))).reshape(3,4,2)
        tasks = [(ie, r) for r in (3,4,5) for ie in range(3)]
        capacities = []
        for task, cap in zip(tasks, workers.map(measure, tasks)):
            capacities.append(cap)
            print("measurement complete", task, flush=True)
    np.savez_compressed(RESULTS / "calibration_replicas.npz", predictions=predictions,
                        snapshots=sizes, extra_caps=np.array(capacities).reshape(3,3,24,3,5))


if __name__ == "__main__":
    run()
