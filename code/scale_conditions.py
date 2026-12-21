"""Which scale condition is violated at the points where the capacity grows nearly as Z?

For sharp steps the rank argument gives [C]_J <= M Z, so the square-root form C ~ (ZM)^(1/2)/s can hold only for
M Z s^2 >> 1 (not Z >~ 1). Rounding enters through k_*/A_n = 0.66 (M/Z)^(1/2) / (s Kbar_n), the ratio of the
wave number at which a mode is half captured (cusp approximation, C << M) to the slope scale of the steps
(nu/A_n = 0.33/Kbar_n). This script prints, for selected (M, s) columns of the stored measurements of
capacity_second_pools.py (T0 = 0.3, eps = 0.1, generations 7..18), the local exponent d ln C / d ln Z between
successive generations together with M Z s^2 and k_*/A_n at generation n, a summary for Z < 1 (n = 7..12)
grouped by these two conditions, and the factor <nu><1/nu> over the window for n = 16..24.
Stored arrays only: reads ../results/capacity_second_pools.npz and crossing_statistics.npz.
Run from this folder:
    python scale_conditions.py | tee ../results/scale_conditions_log.txt
"""
import numpy as np

G = np.load("../results/capacity_second_pools.npz")
Ms, ss = G["Ms"], G["s_values"]
meas, Z, Kb = G["meas_T0.3"], G["Z_T0.3"], G["s_n_T0.3"]
ie = 1
cols = [(2, 0), (2, 2), (2, 3), (2, 4), (0, 2), (0, 4)]
print("T0 = 0.3, eps = 0.1; per column (M, s): local exponent n -> n+1 / M Z s^2 / k_*/A_n at n")
print("  n   Z_n     Kbar_n | " + " | ".join(f"M={Ms[a]:4d} s={ss[b]:.2f}      " for a, b in cols))
for g in range(6, 18):
    row = f"{g + 1:3d} {Z[ie, g]:7.3f} {Kb[g]:7.1f} |"
    for a, b in cols:
        M, s = Ms[a], ss[b]
        e = np.log(meas[ie, g + 1, a, b] / meas[ie, g, a, b]) / np.log(Z[ie, g + 1] / Z[ie, g])
        row += f" {e:4.2f} / {M * Z[ie, g] * s * s:7.2f} / {0.66 * np.sqrt(M / Z[ie, g]) / (s * Kb[g]):6.2f} |"
    print(row)
# summary for Z < 1 (n = 7..12)
sel = [(g, a, b) for g in range(6, 12) for a, b in cols]
e = np.array([np.log(meas[ie, g + 1, a, b] / meas[ie, g, a, b]) / np.log(Z[ie, g + 1] / Z[ie, g]) for g, a, b in sel])
r = np.array([Ms[a] * Z[ie, g] * ss[b] ** 2 for g, a, b in sel])
k = np.array([0.66 * np.sqrt(Ms[a] / Z[ie, g]) / (ss[b] * Kb[g]) for g, a, b in sel])
print(f"\nZ < 1 (n = 7..12), {len(sel)} entries: exponent {e.min():.2f}..{e.max():.2f};"
      f" M Z s^2 {r.min():.2f}..{r.max():.1f}; k_*/A_n {k.min():.2f}..{k.max():.1f}")
for lab, m in (("M Z s^2 >= 10 and k_*/A_n >= 1", (r >= 10) & (k >= 1)), ("M Z s^2 < 10", r < 10),
               ("M Z s^2 >= 10 and k_*/A_n < 1", (r >= 10) & (k < 1))):
    print(f"   {lab:32s}: {int(m.sum()):2d} entries, exponent " + (f"{e[m].min():.2f}..{e[m].max():.2f}" if m.any() else "-"))

# ---- the uniform-rate form in 1/Z_n with a rate that varies across the window: 1/Z_n is replaced by <mu/nu>, the uniform average over
# the window; relative to the uniform-rate form this is the factor <nu><1/nu> >= 1 (Cauchy-Schwarz).
A = np.load("../results/crossing_statistics.npz")
xg, wg = A["xg"], A["wg"]
nu_lnT = (A["pK0"] * A["absa"]).mean(axis=0)                     # (generation, 21 nodes), per unit ln T
print("\nfactor <nu><1/nu> over the window (uniform input), T0 = 0.3, from crossing_statistics.npz:")
for iw, eps in enumerate(A["eps"]):
    vals = []
    for g in range(15, 24):
        nu = nu_lnT[g, 7 * iw:7 * iw + 7] * eps / (1.0 + eps * xg)
        vals.append((wg @ nu / 2.0) * (wg @ (1.0 / nu) / 2.0))
    print(f"   eps = {eps}: n = 16..24: " + " ".join(f"{v:.4f}" for v in vals))
