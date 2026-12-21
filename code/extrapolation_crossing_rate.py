"""Extrapolation of the capacity across generations from the crossing rate alone.

The extrapolation of extrapolation.py carries the density at zero, the slope distribution and the
sign kernel of generation n0 = 14 to n = 15..24. Here only the number of crossings is carried:
    Z_eff(n) = Z_eff(n0) 2^(zeta (n - n0)),   zeta = d_s/2 - theta = 1 - 0.25519,
with Z_eff(n0) from the same calibration (key Zeff_<T0> of ../results/capacity_comparison.npz), and
inserted in the two sharp-step closed forms
    cubic form (Z1)          C^2 s^2 (M - C + s^2 Z_eff) = Z_eff (M - C)^2       (hsg.capacity_closed)
    M Psi(u) form (Z2)       C = min[M Psi(Z_eff / (M s^2)), M / (1 + s^2)]       (hsg.psi_cusp).
No slope, sign correlation or density at zero enters. Measured capacities, standard errors and the
settings (389 per temperature, n >= 15) are those stored in ../results/extrapolation.npz.

Printed, for T0 = 0.3 and 0.5 and with the band of agreement max(6 % of C_meas, 2 s.e., 0.5): the
number of settings, settings outside the band, r.m.s., mean signed and largest relative deviation of
the two closed forms with the extrapolated Z_eff, and whether all settings are inside the band with
an r.m.s. of at most 4 %; on the same settings, the slope-resolved extrapolation with published
exponents, the slope-resolved same-generation prediction, the closed forms with the same-generation
Z_eff and the cubic form with theta shifted by -0.05 and +0.05; the subsets below and above 80 % of
the ceiling M / (1 + s^2) and inside and outside the sharp-step domain (Z_eff >= 10 and sharpness
ratio <= 0.05, sharpness ratio from key rho_<T0> of ../results/capacity_comparison.npz); the
statistics by n - n0. Finally the settings of both temperatures below 80 % of the ceiling are pooled.

Run from code/:
    python extrapolation_crossing_rate.py    summary to standard output, saved as ../results/extrapolation_crossing_rate_log.txt
Output: ../results/extrapolation_crossing_rate.npz (Z1_<T0>, Z2_<T0>: closed forms with the
extrapolated Z_eff; Z1_same_<T0>, Z2_same_<T0>: with the same-generation Z_eff; low_<T0>, sharp_<T0>:
masks of the subsets; zeff_extrapolated_<T0>).
"""
import numpy as np
import hsg

RESULTS = "../results"
THETA, DS_HALF, N0 = 0.25519, 1.0, 14
DEPTH = 24


def closed_forms(zeff, Ms, S):
    """Cubic form (z1) and M Psi(u) form cut at the ceiling (z2) for Z_eff of shape (eps, n): arrays (eps, n, M, s)."""
    z1 = np.empty(zeff.shape + (len(Ms), len(S))); z2 = np.empty_like(z1)
    for idx in np.ndindex(*zeff.shape):
        for iM, M in enumerate(Ms):
            for i_s, s in enumerate(S):
                z1[idx + (iM, i_s)] = hsg.capacity_closed(zeff[idx], M, s)
                z2[idx + (iM, i_s)] = min(M * hsg.psi_cusp(zeff[idx] / (M * s * s)), M / (1.0 + s * s))
    return z1, z2


def extrapolated(zeff, theta):
    dn = np.arange(1, DEPTH + 1) - N0
    return zeff[:, N0 - 1][:, None] * 2.0 ** ((DS_HALF - theta) * dn)[None, :]


def stats(meas, se, pred, dom):
    dev = meas - pred; tol = np.maximum(np.maximum(0.06 * meas, 2 * se), 0.5); rel = dev / meas
    n = int(dom.sum()); nbad = int((np.abs(dev)[dom] > tol[dom]).sum())
    rms = float(np.sqrt(np.mean(rel[dom] ** 2)))
    return dict(n=n, nbad=nbad, rms=rms, mean=float(np.mean(rel[dom])), worst=float(np.max(np.abs(rel[dom]))),
                ok=nbad == 0 and rms <= 0.04)


def line(name, st, inside=False):
    return (f"{name}: {st['n']} settings; outside the band {st['nbad']}; r.m.s. {100 * st['rms']:.2f} %;"
            f" mean signed (measured - predicted) {100 * st['mean']:+.2f} %; largest {100 * st['worst']:.1f} %"
            + (f" -> {'all inside the band, r.m.s. <= 4 %' if st['ok'] else 'not all inside the band or r.m.s. > 4 %'}" if inside else ""))


if __name__ == "__main__":
    E = np.load(RESULTS + "/extrapolation.npz"); R = np.load(RESULTS + "/capacity_comparison.npz")
    Ms, S = E["Ms"], E["s_values"]
    ceil = (Ms[:, None] / (1.0 + S[None, :] ** 2))[None, None]
    gens = np.arange(DEPTH)[None, :, None, None]
    inside, save, joint = {}, {}, {k: [] for k in ("meas", "se", "Z1", "Z2", "X1", "printed", "low")}
    for ir, tag in enumerate(("T0.3", "T0.5")):
        meas, se, dom, printed, x1 = (E[f"{k}_{tag}"] for k in ("meas", "se", "dom", "printed", "pred_X1"))
        zeff = R[f"Zeff_{tag}"]; rho = R[f"rho_{tag}"]
        z1, z2 = closed_forms(extrapolated(zeff, THETA), Ms, S)
        s1, s2 = closed_forms(zeff, Ms, S)
        low = dom & (printed <= 0.8 * ceil)
        sharp = dom & (zeff[:, :, None, None] >= 10.0) & (rho <= 0.05)
        print(f"\n================ {tag}: {int(dom.sum())} settings of the extrapolation comparison (n >= {N0 + 1}) ================")
        print("--- closed forms with the extrapolated crossing rate ---")
        for name, pred in (("Z1", z1), ("Z2", z2)):
            key = name + "ab"[ir]; st = stats(meas, se, pred, dom); inside[key] = st["ok"]
            print(line(f"{'cubic form' if name == 'Z1' else 'M Psi(u) cut at the ceiling'}, crossing rate alone", st, True))
        print("--- other predictions on the same settings ---")
        print(line("slope-resolved extrapolation, published exponents", stats(meas, se, x1, dom)))
        print(line("slope-resolved, same-generation statistics", stats(meas, se, printed, dom)))
        print(line("cubic form, same-generation Z_eff", stats(meas, se, s1, dom)))
        print(line("M Psi(u) cut, same-generation Z_eff", stats(meas, se, s2, dom)))
        for th in (0.205, 0.305):
            zt, _ = closed_forms(extrapolated(zeff, th), Ms, S)
            st = stats(meas, se, zt, dom)
            print(line(f"cubic form with theta = {th}", st) + f"; all inside the band with r.m.s. <= 4 %: {'yes' if st['ok'] else 'no'}")
        for label, sub in (("below 80 % of the ceiling", low), ("at or above 80 % of the ceiling", dom & ~low),
                           ("Z_eff >= 10 and sharpness ratio <= 0.05", sharp), ("outside that sharp-step domain", dom & ~sharp)):
            print(f"--- subset: {label} ({int(sub.sum())} settings) ---")
            if sub.any():
                for name, pred in (("cubic form, extrapolated Z_eff", z1), ("M Psi(u) cut, extrapolated Z_eff", z2), ("slope-resolved extrapolation", x1),
                                   ("slope-resolved same-generation", printed), ("cubic form, same-generation Z_eff", s1)):
                    print("  " + line(name, stats(meas, se, pred, sub)))
        print("by n - n0: settings | r.m.s. %, mean signed %, outside for cubic form | M Psi(u) cut | slope-resolved extrapolation;"
              " then the same below 80 % of the ceiling")
        for D in range(1, DEPTH - N0 + 1):
            row = f"  dn = {D:2d}:"
            for sub in (dom & (gens == N0 - 1 + D), low & (gens == N0 - 1 + D)):
                row += f" {int(sub.sum()):3d} |"
                for pred in (z1, z2, x1):
                    if sub.any():
                        st = stats(meas, se, pred, sub); row += f" {100 * st['rms']:5.2f} {100 * st['mean']:+6.2f} ({st['nbad']}) |"
                    else:
                        row += "   --            |"
                row += " ||"
            print(row)
        for k, v in (("meas", meas), ("se", se), ("Z1", z1), ("Z2", z2), ("X1", x1), ("printed", printed)):
            joint[k].append(v[low])
        joint["low"].append(int(low.sum()))
        save.update({f"Z1_{tag}": z1, f"Z2_{tag}": z2, f"Z1_same_{tag}": s1, f"Z2_same_{tag}": s2,
                     f"low_{tag}": low, f"sharp_{tag}": sharp, f"zeff_extrapolated_{tag}": extrapolated(zeff, THETA)})

    J = {k: np.concatenate(v) for k, v in joint.items() if k != "low"}
    everything = np.ones(J["meas"].shape, bool)
    print(f"\n================ both temperatures, below 80 % of the ceiling: {J['meas'].size} settings"
          f" ({joint['low'][0]} + {joint['low'][1]}) ================")
    for name in ("Z1", "Z2"):
        st = stats(J["meas"], J["se"], J[name], everything); inside[name + "c"] = st["ok"]
        print(line(f"{'cubic form' if name == 'Z1' else 'M Psi(u) cut at the ceiling'}, crossing rate alone, both temperatures", st, True))
    print(line("slope-resolved extrapolation", stats(J["meas"], J["se"], J["X1"], everything)))
    print(line("slope-resolved, same-generation statistics", stats(J["meas"], J["se"], J["printed"], everything)))
    print("\nall settings inside the band with r.m.s. <= 4 %:", " | ".join(f"{'cubic form' if k[1] == '1' else 'M Psi(u) cut'}, {('T0 = 0.3', 'T0 = 0.5', 'both below 80 % of the ceiling')['abc'.index(k[2])]}: {'yes' if v else 'no'}" for k, v in sorted(inside.items())))
    for name in ("Z1", "Z2"):
        ok = all(inside[name + c] for c in "abc")
        print(f"{'cubic form' if name == 'Z1' else 'M Psi(u) cut at the ceiling'}: all settings inside the band with r.m.s. <= 4 % at T0 = 0.3, at T0 = 0.5 and below 80 % of the ceiling: {'yes' if ok else 'no'}")
    np.savez_compressed(RESULTS + "/extrapolation_crossing_rate.npz", Ms=Ms, s_values=S, **save)
