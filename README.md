# Capacity of a static spin-glass reservoir from temperature chaos

Code and data for the paper *Capacity of a static spin-glass reservoir from temperature chaos: an
exact renormalization-group study on hierarchical lattices*.

The Ising spin glass on a hierarchical lattice is renormalized exactly, block by block. The
coupling of a block of length L, as a function of temperature, changes sign at a rate set by
temperature chaos, so that the end-to-end correlation `tanh K` of the block is a train of rounded
steps. Many such blocks, read out linearly at one temperature, act as a static reservoir for a scalar
input encoded in the temperature. The code computes

* the coupling statistics of large blocks with population dynamics (density at zero, slopes at the
  zeros, rate of sign changes, sign correlation between temperatures);
* the capacity of M blocks read with additive noise s, measured from the feature covariance and
  predicted from those statistics without fitting;
* the prediction of capacity across block sizes, for individual Fourier targets, and with an error
  in the temperature;
* the same quantities for other bond distributions and hierarchies, over the phase diagram, and for
  standard feature families;
* every figure of the paper and of its Supplemental Material.

## Requirements

Python 3 with NumPy, SciPy and Matplotlib (`pip install -r requirements.txt`). The results were
produced with Python 3.14, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11. The figure scripts set their
text with LaTeX and need a LaTeX installation.

## Layout

```
code/      library and scripts; run every script from this folder
results/   stored arrays (.npz); printed output (*_log.txt) of the scripts that run in about a minute
figures/   figures of the paper (fig1-fig6) and of the Supplemental Material (figS1, figS2)
```

`code/hsg.py` holds the exact recursion, the population dynamics, the features, the capacity of a
feature set and the crossing prediction. `code/baselines.py` holds the standard feature families.
Every other file in `code/` is a script that writes one array file to `results/` and prints a
summary, or reads stored arrays and prints or draws.

## Figures from the stored results

```
cd code
python make_figures.py              # Figs. 1-6 -> ../figures/fig1.pdf ... fig6.pdf
python make_supplement_figures.py   # Fig. S1   -> ../figures/figS1.pdf
python input_error_thresholds.py    # Fig. S2   -> ../figures/figS2.pdf
```

These take about half a minute each and use only the arrays in `results/` (Fig. 1 repeats two small
illustrative runs).

## Where each result comes from

| Paper | Scripts | Arrays in `results/` |
|---|---|---|
| Fig. 1 | `make_figures.py`, `method_illustration.py` | (computed on the fly) |
| Crossing statistics, exponents, sign kernel; Fig. 2 | `crossing_statistics.py`, `sign_kernel_errors.py`, `effective_exponents.py`, `sign_kernel_arcsine.py` | `crossing_statistics.npz`, `crossing_statistics_T0.5.npz` |
| Total capacity on independent disorder; Fig. 3, Table I | `capacity_comparison.py`, `calibration_replicas.py`, `sampling_errors.py`, `residuals_by_capacity.py`, `sharing_rules.py`, `kernel_prediction.py`, `prediction_table.py`, `square_root_regime.py`, `scale_conditions.py`, `capacity_second_pools.py` | `capacity_comparison.npz`, `calibration_replicas.npz`, `calibration_quantiles_T0.*.npz`, `kernel_prediction.npz`, `capacity_second_pools.npz` |
| Prediction across block sizes; Fig. 4 | `extrapolation.py`, `extrapolation_sensitivity.py`, `extrapolation_drift.py`, `extrapolation_crossing_rate.py` | `extrapolation.npz`, `extrapolation_drift.npz`, `extrapolation_crossing_rate.npz` |
| Fourier targets; Fig. 5 | `fourier_targets.py`, `fourier_targets_second_pools.py` | `fourier_targets.npz`, `fourier_targets_second_pools.npz` |
| Shared and independent temperature errors; Fig. 6, Fig. S2 | `input_error.py`, `input_error_onset.py`, `input_error_thresholds.py`, `channel_ceiling_constant.py`, `analytic_checks.py` | `input_error.npz` |
| Sampling noise of a measured correlation | `controls.py`, `sampling_noise.py` | `controls.npz`, `sampling_noise.npz` |
| Pools against exact blocks, pool size, sampling errors; Fig. S1 | `exact_vs_pool.py`, `exact_vs_pool_models_base.py`, `exact_vs_pool_models.py`, `legendre_capacity_exact_vs_pool.py`, `legendre_capacity_large_pool.py`, `legendre_estimator_sample_size.py`, `pool_size_T03.py`, `pool_size_T05.py`, `pool_size_input_error.py`, `stored_checks.py`, `make_supplement_figures.py` | `exact_vs_pool*.npz`, `legendre_*.npz`, `pool_size_*.npz` |
| Other bonds and hierarchies; Table S1 | `models_statistics.py`, `models_capacity.py`, `models_input_error.py`, `models_exponents.py`, `bimodal_density_check.py` | `models_*.npz` |
| Phase diagram | `phase_flow.py`, `phase_crossing_statistics.py`, `phase_capacity.py`, `phase_pool_size.py`, `phase_capacity_second_pools.py` | `phase_*.npz` |
| Standard feature families and channel ceiling | `feature_families.py`, `unit_variance_references.py`, `controls.py` | `feature_families.npz`, `controls.npz` |

The docstring at the top of each script states what it computes, its seeds, the files it reads and
writes, and its run time. The longer computations print their summary when they are run (the run
line in the docstring saves it next to the arrays).

## Recomputing everything

Every random draw uses a NumPy generator seeded with a fixed list of integers, given in the script;
reruns reproduce the stored arrays. Scripts that read the output of others must run after them:

1. `crossing_statistics.py` and `crossing_statistics.py 0.5` (coupling statistics at T0 = 0.3 and 0.5)
2. `capacity_comparison.py`, `capacity_second_pools.py`, `input_error.py`, `fourier_targets.py`,
   `models_statistics.py`, `phase_flow.py`, `exact_vs_pool.py`, `legendre_capacity_exact_vs_pool.py`
3. `calibration_replicas.py`, `kernel_prediction.py`, `controls.py`, `pool_size_T03.py`,
   `fourier_targets_second_pools.py`, `feature_families.py`, `pool_size_input_error.py`,
   `models_capacity.py`, `models_input_error.py`, `exact_vs_pool_models_base.py`,
   `exact_vs_pool_models.py`, `phase_crossing_statistics.py`, `legendre_capacity_large_pool.py`,
   `legendre_estimator_sample_size.py`
4. `extrapolation.py`, `pool_size_T05.py`, `sampling_noise.py`, `phase_capacity.py`
5. `extrapolation_drift.py`, `extrapolation_crossing_rate.py`, `phase_capacity_second_pools.py`,
   `phase_pool_size.py`
6. all remaining scripts (each takes seconds to minutes; most only read stored arrays) and the three
   figure scripts

The longest computations on a ten-core laptop were `pool_size_T03.py` (about 8 h),
`pool_size_T05.py` (2.5 h), `legendre_capacity_exact_vs_pool.py` (1.8 h), `capacity_comparison.py`
(1.4 h) and `kernel_prediction.py` (1.2 h); the whole set takes about a day. Scripts that use
several processes are best run with `VECLIB_MAXIMUM_THREADS=1` (or the equivalent for the local
BLAS) so that each process uses one thread.

## Conventions

* *Pools.* A pool holds P coupling curves K(T) of one generation; each member of the next generation
  is computed by the exact recursion from 8 parents drawn from the current pool, with the same
  parents at every temperature. Calibration pools (2^20 members) supply the crossing statistics;
  separate measurement pools (32 768 members) supply the capacities that are compared with the
  prediction.
* *Settings.* A setting is one combination of temperature window (T0, half-width ε), generation n,
  number of features M and read-out noise s. The input x in [-1, 1] sets T = T0 (1 + ε x).
* *Array keys.* `meas_*` and `se_*` are mean measured capacities and their standard errors over
  pools; `printed_*` is the crossing prediction of the paper; `dom_*` are boolean masks of the
  settings used in a comparison; `T0.3`, `T0.5` name the temperature.
* *Band of agreement.* A prediction and a measured mean agree when they differ by less than the
  largest of 6 % of the measured mean, two standard errors and 0.5 capacity units.

## License

MIT, see `LICENSE`.
