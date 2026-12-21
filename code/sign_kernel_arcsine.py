"""Sign kernel against the arcsine law of the correlation function of the couplings.

If the couplings K(T) and K(T') of one block at two temperatures are jointly Gaussian with correlation
coefficient C (more generally: elliptically distributed), then
        <sign K(T) sign K(T')> = (2 / pi) arcsin C          (the arcsine law).
C as a function of block size and temperature difference is the published quantity of temperature
chaos on this lattice (Sasaki and Martin, PRL 91, 097201 (2003): 1 - C ~ (L / l)^(2 zeta) for
L << l, C ~ exp[-(L / l)^alpha], alpha = 1.18(2), for L >> l). Where the law holds, the sign kernel S,
which enters the crossing prediction of the capacity as a measured input, follows from C.

Inputs: the stored arrays of crossing_statistics.py, ../results/crossing_statistics.npz (T0 = 0.3) and
../results/crossing_statistics_T0.5.npz (T0 = 0.5); pools of 2^20 couplings, four seeds, generations
1..24, for the pair (T0, T0 (1 + delta)), delta = 1e-8 .. 10^-0.5 (61 values):
D = <(K_a / s_a - K_b / s_b)^2>, hence C = 1 - D / 2 exactly; flip = P(sign K_a != sign K_b), hence
S = 1 - 2 flip. No simulation is run.

Printed for T0 = 0.3 and 0.5, for the generations n = 14..24 and every stored separation with
0.01 <= tau <= 2, tau = nu_n delta (nu_n the rate of sign changes per unit ln T at T0), with S and C
the means over the four seeds:
 - the largest |S - (2 / pi) arcsin C| by generation, with its signed value and standard error over
   the seeds, and over all generations against the band 0.01. For scale: the Poisson form
   exp(-2 tau) differs from S by up to 0.047 at n = 24, and the spread of S over n = 14..24 is up to
   0.021 (output of crossing_statistics.py);
 - the largest |S - exp(-2 tau)| on the same separations and the r.m.s. of both differences;
 - S, (2 / pi) arcsin C, exp(-2 tau) and C at fixed tau for the generations 14, 19 and 24;
 - the local exponents of C at small and at large separation, beside the published forms
   (1 - C ~ delta^2 at fixed block size; -ln C ~ delta^(alpha / zeta), alpha / zeta =
   1.18 / 0.7448 = 1.58).

Run from code/:
    python sign_kernel_arcsine.py    summary to standard output, saved as ../results/sign_kernel_arcsine_log.txt
"""
import numpy as np

TOL, G_FIRST = 0.01, 13                                              # generations 14..24
agrees = {}
for name, T0, path in (("T0 = 0.3", 0.3, "../results/crossing_statistics.npz"), ("T0 = 0.5", 0.5, "../results/crossing_statistics_T0.5.npz")):
    A = np.load(path)
    delta = A["deltas"]; nseed = A["D"].shape[0]
    nu = (A["pK0"] * A["absa"]).mean(axis=0)[:, 3]                   # per unit ln T at T0, (generation,)
    Kbar = A["s"].mean(axis=0)[:, 3]
    C_seed = 1.0 - 0.5 * A["D"]; S_seed = 1.0 - 2.0 * A["flip"]      # (seed, generation, delta)
    arc_seed = 2.0 / np.pi * np.arcsin(np.clip(C_seed, -1.0, 1.0))
    C, S = C_seed.mean(axis=0), S_seed.mean(axis=0)
    arc = 2.0 / np.pi * np.arcsin(np.clip(C, -1.0, 1.0))
    diff_se = (S_seed - arc_seed).std(axis=0, ddof=1) / np.sqrt(nseed)
    print(f"=== T0 = {T0}: pools of 2^20 couplings, {nseed} seeds; S = 1 - 2 flip, C = 1 - D/2, tau = nu_n delta ===")
    print("  n   Kbar_n   points with 0.01 <= tau <= 2 | largest |S - (2/pi) arcsin C| (at tau; signed value ± s.e.) |"
          " largest |S - exp(-2 tau)| | r.m.s. of the two differences")
    worst = 0.0; tot_a, tot_p, npts = 0.0, 0.0, 0
    for g in range(G_FIRST, 24):
        tau = nu[g] * delta
        sel = (tau >= 0.01) & (tau <= 2.0)
        da = S[g, sel] - arc[g, sel]; dp = S[g, sel] - np.exp(-2.0 * tau[sel])
        i = int(np.argmax(np.abs(da)))
        worst = max(worst, float(np.abs(da).max()))
        tot_a += float(np.sum(da ** 2)); tot_p += float(np.sum(dp ** 2)); npts += int(sel.sum())
        print(f" {g + 1:3d} {Kbar[g]:7.1f}   {int(sel.sum()):3d} | {np.abs(da).max():.4f} (tau = {tau[sel][i]:.2f}; {da[i]:+.4f} ± {diff_se[g, sel][i]:.4f}) |"
              f" {np.abs(dp).max():.4f} | {np.sqrt(np.mean(da ** 2)):.4f}  {np.sqrt(np.mean(dp ** 2)):.4f}")
    ok = worst <= TOL
    agrees[name] = ok
    print(f"T0 = {T0}: largest |S - (2/pi) arcsin C| over n = 14..24 and 0.01 <= tau <= 2: {worst:.4f} ->",
          f"within {TOL}" if ok else f"above {TOL}")
    print(f"   over all {npts} points: r.m.s. of S - (2/pi) arcsin C: {np.sqrt(tot_a / npts):.4f}; of S - exp(-2 tau): {np.sqrt(tot_p / npts):.4f}")
    # ---- table at fixed tau, generations 14, 19 and 24 (interpolated in ln tau, as in crossing_statistics.py)
    taus = np.array([0.01, 0.03, 0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0])
    for g in (13, 18, 23):
        tau = nu[g] * delta
        okt = (taus >= tau[0]) & (taus <= tau[-1])
        f = lambda y: np.interp(np.log(taus[okt]), np.log(tau), y)
        print(f"   n = {g + 1}: tau            ", " ".join(f"{t:7.2f}" for t in taus[okt]))
        print("           S              ", " ".join(f"{v:7.4f}" for v in f(S[g])))
        print("           (2/pi) arcsin C", " ".join(f"{v:7.4f}" for v in f(arc[g])))
        print("           exp(-2 tau)    ", " ".join(f"{v:7.4f}" for v in np.exp(-2.0 * taus[okt])))
        print("           C              ", " ".join(f"{v:7.4f}" for v in f(C[g])))
    # ---- the correlation function itself, beside the published forms
    print("   local exponents of the correlation function (generation: d ln(1 - C) / d ln delta for tau <= 0.03;"
          " d ln(-ln C) / d ln delta for 0.05 <= C <= 0.6)")
    for g in (13, 16, 19, 21, 23):
        tau = nu[g] * delta
        small = (tau <= 0.03) & (1.0 - C[g] > 1e-13)
        e1 = np.polyfit(np.log(delta[small]), np.log(1.0 - C[g, small]), 1)[0] if small.sum() >= 3 else np.nan
        large = (C[g] >= 0.05) & (C[g] <= 0.6)
        e2 = np.polyfit(np.log(delta[large]), np.log(-np.log(C[g, large])), 1)[0] if large.sum() >= 3 else np.nan
        print(f"      n = {g + 1}: {e1:.3f} ({int(small.sum())} points; published form: 2)   {e2:.3f} ({int(large.sum())} points;"
              f" published alpha / zeta = 1.58)")
    print()
print("largest |S - (2/pi) arcsin C| within 0.01:", " | ".join(f"{k}: {'yes' if v else 'no'}" for k, v in agrees.items()),
      "| both temperatures:", "yes" if all(agrees.values()) else "no")
