"""Collective resolution and single-block decorrelation under a common input error (T0 = 0.3).

Two first generations are compared at the same relative input error r:
 - capacity: the first generation at which the mean capacity with a common error reaches 0.95 C_max(r),
   measured and predicted, for every window, feature count M and read-out noise s of
   ../results/input_error.npz, on the grid-resolved generations (Z <= N/20);
 - single block: the first generation at which the disorder-averaged coupling correlation
   c_K = 1 - D / 2 at the relative temperature separation eps r falls to 0.5 or below, from the pools of
   2^20 couplings in ../results/crossing_statistics.npz (interpolated linearly in the logarithm of the
   separation).
Writes the grid of first generations as ../figures/figS2.pdf (Fig. S2 of the Supplemental Material)
and prints both grids, the agreement of measured and predicted first generations, and one example
(eps = 0.1, r = 0.01, M = 1024, s = 0.05, generations 13 and 14).

Run from code/ (reads stored arrays only; a few seconds):
    python input_error_thresholds.py | tee ../results/input_error_thresholds_log.txt
"""
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import Normalize

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def first_hit(gens, crossed):
    """Integer generation, <=first if present at entry, or an explicit missing hit."""
    hits = gens[crossed]
    if not hits.size:
        return None, "—"
    gen = int(hits[0])
    return gen, f"≤{gen}" if gen == gens[0] else str(gen)


def at_separation(grid, values, delta):
    """Interpolate the last axis linearly in log relative temperature separation."""
    if not grid[0] <= delta <= grid[-1]:
        raise ValueError(f"separation {delta:g} is outside the measured range")
    j = np.searchsorted(grid, delta)
    if np.isclose(grid[j], delta, rtol=1e-12, atol=0):
        return values[..., j]
    weight = np.log(delta / grid[j - 1]) / np.log(grid[j] / grid[j - 1])
    return (1 - weight) * values[..., j - 1] + weight * values[..., j]


def plot(grids, run):
    fig, axes = plt.subplots(1, len(grids), figsize=(6.8, 5.3), sharey=True)
    cm = plt.get_cmap("YlGnBu")
    norm = Normalize(6, 25)
    names = ["Block overlap"] + [f"{m} / {s:g}" for m in run["Ms"] for s in run["s_values"]]
    for ax, (eps, grid) in zip(axes, grids):
        data = np.array([[np.nan if cell[0] is None else cell[0] for cell in row] for row in grid])
        ax.set_facecolor("#eeeeee")
        ax.imshow(data, aspect="auto", cmap=cm, norm=norm)
        for i, row in enumerate(grid):
            for j, (gen, label) in enumerate(row):
                ax.text(j, i, label, ha="center", va="center", fontsize=8,
                        color="white" if gen is not None and gen >= 19 else "#15202b")
        for y in (.5, 5.5, 10.5):
            ax.axhline(y, color="white", lw=2)
        ax.set_xticks(range(len(run["rs"])), [f"{r:g}" for r in run["rs"]])
        ax.set_yticks(range(len(names)), names)
        ax.tick_params(length=0, labelsize=8)
        ax.set_title(rf"$\varepsilon={eps:g}$", fontsize=11)
        ax.set_xlabel("Relative input error $r$")
    axes[0].set_ylabel("Capacity rows: feature count $M$ / read-out noise $s$")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/figS2.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def compare(run, stats):
    gens, capacity, prediction = run["gens"], run["meas"], run["pred"]
    corr = 1 - stats["D"].mean(axis=0) / 2
    grids = []
    agreements = {"both observed": 0, "both missing": 0, "one missing": 0}
    differences = []
    for iw, eps in enumerate(run["eps"]):
        resolved = run["Z"][iw] <= int(run["N"]) / 20
        ns = gens[resolved]
        overlap = []
        print(f"\nWindow {eps:g}: coupling n=1..24, capacity n={ns[0]}..{ns[-1]}")
        print("r =", run["rs"], "     — = no hit in range; ≤ = present at first generation")
        for r in run["rs"]:
            ck = at_separation(stats["deltas"], corr, eps * r)
            overlap.append(first_hit(stats["n"], ck <= .5))
        print("block c_K <= 0.5:", " ".join(x[1] for x in overlap))
        grid = [overlap]
        for im, m in enumerate(run["Ms"]):
            for js, s in enumerate(run["s_values"]):
                row, predicted = [], []
                for ir, ceiling in enumerate(run["bound"]):
                    measured = capacity[iw, resolved, ir + 1, 0, im, js]
                    model = prediction[iw, resolved, ir + 1, 0, im, js]
                    observed = first_hit(ns, measured >= .95 * ceiling)
                    expected = first_hit(ns, model >= .95 * ceiling)
                    row.append(observed)
                    predicted.append(expected)
                    if observed[0] is None and expected[0] is None:
                        agreements["both missing"] += 1
                    elif observed[0] is None or expected[0] is None:
                        agreements["one missing"] += 1
                    else:
                        agreements["both observed"] += 1
                        differences.append(abs(observed[0] - expected[0]))
                grid.append(row)
                print(f"M={m:4} s={s:4.2f}  measured " + " ".join(f"{x[1]:>3}" for x in row)
                      + "  predicted " + " ".join(f"{x[1]:>3}" for x in predicted))
        grids.append((eps, grid))
    print("\nCommon-error means at 0.95 of each channel ceiling:", agreements)
    offsets, counts = np.unique(differences, return_counts=True)
    print("Absolute difference of first sampled generations where both hit:",
          dict(zip(offsets.tolist(), counts.tolist())))
    return grids


if __name__ == "__main__":
    with np.load(RESULTS / "input_error.npz") as run, np.load(RESULTS / "crossing_statistics.npz") as stats:
        grids = compare(run, stats)
        plot(grids, run)
        iw, ir, im, js = 0, 1, 2, 0
        r, eps = run["rs"][ir], run["eps"][iw]
        delta = eps * r
        kcorr = 1 - at_separation(stats["deltas"], stats["D"], delta) / 2
        flip = at_separation(stats["deltas"], stats["flip"], delta)
        print(f"\nExample: T0=.3, eps={eps:g}, r={r:g}, M={run['Ms'][im]}, s={run['s_values'][js]:g}")
        for n in (13, 14):
            i = int(np.flatnonzero(run["gens"] == n)[0])
            cap = run["meas"][iw, i, ir + 1, 0, im, js]
            se = run["se"][iw, i, ir + 1, 0, im, js]
            ceiling = run["bound"][ir]
            print(f"n={n}: C={cap:.4f} (pool SE {se:.4f}), ceiling={ceiling:.4f}, "
                  f"C/ceiling={cap/ceiling:.5f}, c_K={kcorr[:, n-1].mean():.7f}, "
                  f"flip fraction range {flip[:, n-1].min():.6f}..{flip[:, n-1].max():.6f}")
