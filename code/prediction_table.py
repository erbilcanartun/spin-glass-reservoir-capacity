"""Four capacity predictions against six measurement pools per window, on the stored domain of the
main comparison (dom_printed_* of capacity_comparison.npz).

Predictions: the stored crossing prediction; the count rule (capacity(profile=True) of
sharing_rules.spectrum_factory); the variance-resolved and the standard kernel baseline of
kernel_prediction.py. Measurements: the pools of capacity_comparison.py and, at T0 = 0.5, the three
further pools per window of calibration_replicas.py. Prints the r.m.s. relative deviations with the
pools of capacity_comparison.py alone (checked against the reference values [0.80, 0.63, 1.11, 3.27]
at T0 = 0.3 and [0.92, 0.73, 1.33, 2.56] at T0 = 0.5, to 0.005) and with six pools, and the number
of settings outside the band max(6 % of C, 2 s.e., 0.5).

Reads ../results/capacity_comparison.npz, kernel_prediction.npz, calibration_replicas.npz,
crossing_statistics.npz and crossing_statistics_T0.5.npz. Run from this folder:
    python prediction_table.py | tee ../results/prediction_table_log.txt
"""
import numpy as np

from sharing_rules import RESULTS, load_results, spectrum_factory


def report(ref, kernel, extra, tag, stats_file, previous):
    mask = ref["dom_printed_" + tag]
    step = ref["printed_" + tag][mask]
    with np.load(RESULTS / (stats_file + ".npz")) as stats:
        spectrum = spectrum_factory(dict(stats))
    count = np.array([
        spectrum(ref["eps"][iw], g+1).capacity(ref["Ms"][im], ref["s_values"][js], profile=True)
        for iw, g, im, js in np.argwhere(mask)
    ])
    predictions = np.stack([step, count, kernel["variance_" + tag][mask], kernel["standard_" + tag][mask]])
    pools = ref["caps_seed_" + tag]
    def scores(mean):
        return 100 * np.sqrt(np.mean(((predictions - mean) / mean)**2, axis=1))
    original = pools.mean(axis=0)[mask]
    np.testing.assert_allclose(scores(original), previous, rtol=0, atol=.005)
    if tag == "T0.5":
        pools = np.concatenate((pools, extra), axis=0)
    assert len(pools) == 6
    mean = pools.mean(axis=0)[mask]
    se = pools[:, mask].std(axis=0, ddof=1) / np.sqrt(len(pools))
    tolerance = np.maximum(np.maximum(.06*mean, 2*se), .5)
    print(tag, mask.sum(), "settings, 6 pools/window")
    print("RMS (%), pools of capacity_comparison:", scores(original))
    print("RMS (%), six pools per window:", scores(mean))
    print("outside max(6 %, 2 s.e., 0.5) with six-pool means and s.e.:",
          (abs(predictions - mean) > tolerance).sum(axis=1))


if __name__ == "__main__":
    ref = load_results("capacity_comparison")
    with np.load(RESULTS / "kernel_prediction.npz") as kernel, np.load(RESULTS / "calibration_replicas.npz") as replicas:
        report(ref, kernel, replicas["extra_caps"], "T0.3", "crossing_statistics", [.80,.63,1.11,3.27])
        report(ref, kernel, replicas["extra_caps"], "T0.5", "crossing_statistics_T0.5", [.92,.73,1.33,2.56])
