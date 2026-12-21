"""Ising spin glass on the d = 3, b = 2 hierarchical lattice: exact RG, features, capacity.

Lattice. Generation 0 is one bond between two terminal spins. Generation n is obtained by replacing
every bond of generation n-1 by 4 parallel branches of 2 bonds in series (8 bonds, 4 new spins).
A generation-n block has 8^n bonds and its terminals are 2^n bonds apart.

Exact recursion (zero field, K = J/T). Summing over the middle spin of two bonds in series gives
tanh K' = tanh K1 tanh K2; bonds in parallel add. Hence, for one unit,
    K' = sum_{a=1..4} artanh(tanh K_a1 tanh K_a2).
Observable. After all internal spins of a generation-n block are summed over, the weight of the two
terminal spins is A exp(K^(n) s s') (no field term, by the global spin-flip symmetry), so the
terminal correlation of the isolated block is <s s'> = tanh K^(n).

`check_unit()` verifies the recursion against a brute-force sum over the 4 internal spins.
"""
import itertools
import numpy as np
from numpy.polynomial import legendre


def logcosh(x):
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax))


def combine(K8):
    """One RG step. K8[..., a, s]: bond s (0, 1) of branch a (0..3). Returns K' with shape K8.shape[:-2].
    Uses artanh(tanh a tanh b) = [ln cosh(a+b) - ln cosh(a-b)] / 2, stable at strong coupling."""
    a, b = K8[..., 0], K8[..., 1]
    return 0.5 * np.sum(logcosh(a + b) - logcosh(a - b), axis=-1)


def check_unit(trials=20, seed=0):
    """Max |tanh K' - <s s'>| between `combine` and a brute-force trace of one unit."""
    r = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        K = r.standard_normal((4, 2)) * r.uniform(0.2, 3.0)
        z = {}
        for s, sp in itertools.product((-1, 1), repeat=2):
            tot = 0.0
            for mid in itertools.product((-1, 1), repeat=4):
                tot += np.exp(sum(K[a, 0] * s * mid[a] + K[a, 1] * mid[a] * sp for a in range(4)))
            z[s, sp] = tot
        corr = (z[1, 1] + z[-1, -1] - z[1, -1] - z[-1, 1]) / sum(z.values())
        worst = max(worst, abs(corr - np.tanh(combine(K))))
    return worst


# ---------------------------------------------------------------- exact lattice (tree)
def tree_block(rng, depth, T, keep, batch_elems=6_000_000):
    """Exact generation-`depth` block with 8^depth independent bonds J ~ N(0, 1), at temperatures T (N,).
    Returns {level: K array (N, c)} for level = 1..depth, c = min(keep, 8^(depth-level)): the first c
    sub-blocks of that level (disjoint bonds, hence independent samples)."""
    N = len(T)
    if depth > 6:
        subs = [tree_block(rng, depth - 1, T, keep, batch_elems) for _ in range(8)]
        out = {}
        for lev in range(1, depth):
            out[lev] = np.concatenate([s[lev] for s in subs], axis=1)[:, :keep]
        top = np.stack([s[depth - 1][:, 0] for s in subs], axis=1)      # (N, 8)
        out[depth] = combine(top.reshape(N, 1, 4, 2))
        return out
    J = rng.standard_normal(8 ** depth)
    out = {lev: np.empty((N, min(keep, 8 ** (depth - lev)))) for lev in range(1, depth + 1)}
    step = max(1, batch_elems // len(J))
    for i in range(0, N, step):
        K = J[None, :] / T[i:i + step, None]
        for lev in range(1, depth + 1):
            K = combine(K.reshape(K.shape[0], -1, 4, 2))
            out[lev][i:i + step] = K[:, :out[lev].shape[1]]
    return out


def tree_two_temperature_sums(rng, depth, T0, delta):
    """Exact block at T0 and T0(1 + delta). Returns array (depth, 4): per level
    [count, sum Ka^2, sum Kb^2, sum (Ka - Kb)^2] over all 8^(depth-level) sub-blocks."""
    if depth > 7:
        acc = np.zeros((depth, 4)); tops = []
        for _ in range(8):
            s, top = tree_two_temperature_sums(rng, depth - 1, T0, delta)
            acc[:depth - 1] += s; tops.append(top)
        K = combine(np.stack(tops, axis=1).reshape(2, 1, 4, 2))          # (2, 1)
        acc[depth - 1] = [1, K[0, 0] ** 2, K[1, 0] ** 2, (K[0, 0] - K[1, 0]) ** 2]
        return acc, K[:, 0]
    J = rng.standard_normal(8 ** depth)
    K = np.stack([J / T0, J / (T0 * (1.0 + delta))])
    acc = np.zeros((depth, 4))
    for lev in range(1, depth + 1):
        K = combine(K.reshape(2, -1, 4, 2))
        acc[lev - 1] = [K.shape[1], np.sum(K[0] ** 2), np.sum(K[1] ** 2), np.sum((K[0] - K[1]) ** 2)]
    return acc, K[:, 0]


def distance_from_sums(acc):
    """Normalised distance D = <(Ka/sa - Kb/sb)^2>, s^2 = <K^2>, from the sums above; also sa."""
    n, saa, sbb, sdd = acc.T
    D = (sdd - (np.sqrt(saa) - np.sqrt(sbb)) ** 2) / np.sqrt(saa * sbb)
    return D, np.sqrt(saa / n)


# ---------------------------------------------------------------- pool
def pool_features(rng, P, depth, T, n_out, batch_elems=2_000_000):
    """Pool of P couplings, J ~ N(0, 1); at every generation each new coupling takes its 8 parents at
    random from the pool (fresh wiring per generation, identical for all temperatures).
    Returns float32 array (depth, N, n_out): tanh K of the first n_out members at each generation."""
    N = len(T)
    J = rng.standard_normal(P)
    wiring = [rng.integers(0, P, size=(P, 4, 2)) for _ in range(depth)]
    out = np.empty((depth, N, n_out), dtype=np.float32)
    step = max(1, batch_elems // P)
    for i in range(0, N, step):
        K = J[None, :] / T[i:i + step, None]
        for g in range(depth):
            K = combine(K[:, wiring[g]])
            out[g, i:i + step] = np.tanh(K[:, :n_out])
    return out


def pool_two_temperature(rng, P, depth, T0, delta):
    """Pool at T0 and T0(1 + delta), same wiring. Returns (D_n, s_n) for n = 1..depth."""
    J = rng.standard_normal(P)
    K = np.stack([J / T0, J / (T0 * (1.0 + delta))])
    D, s = [], []
    for _ in range(depth):
        K = combine(K[:, rng.integers(0, P, size=(P, 4, 2))])
        acc = np.array([[P, np.sum(K[0] ** 2), np.sum(K[1] ** 2), np.sum((K[0] - K[1]) ** 2)]])
        d, sa = distance_from_sums(acc)
        D.append(d[0]); s.append(sa[0])
    return np.array(D), np.array(s)


def critical_temperature(P=1_000_000, seed=5, iters=14, gens=60):
    """Bisection on the flow of the pool: width of K grows (spin glass) or shrinks (paramagnet)."""
    def to_sg(T):
        r = np.random.default_rng(seed)
        K = r.standard_normal(P) / T
        for _ in range(gens):
            K = combine(K[r.integers(0, P, (P, 4, 2))])
            s = K.std()
            if s > 50:
                return True
            if s < 1e-3:
                return False
        return None
    lo, hi = 0.5, 1.5
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f = to_sg(mid)
        if f is None:
            break
        lo, hi = (mid, hi) if f else (lo, mid)
    return lo, hi


# ---------------------------------------------------------------- capacity
RIDGES = (1e-9, 1e-7, 1e-5, 1e-3, 1e-1)


def legendre_targets(x, D):
    """Orthonormal Legendre targets of degree 1..D for x uniform on [-1, 1]; shape (N, D)."""
    return legendre.legvander(x, D)[:, 1:] * np.sqrt(2 * np.arange(1, D + 1) + 1)


def capacities(F, Y, ntr, nva):
    """Capacity of each target (Dambre et al. 2012): 1 - min_w <(y - w.f)^2>/<y^2>, estimated with
    ridge regression on the first ntr rows, ridge chosen per target on the next nva rows, value
    reported on the remaining rows and clipped to [0, 1]. Features are centred and scaled."""
    tr, va, te = slice(0, ntr), slice(ntr, ntr + nva), slice(ntr + nva, None)
    F = np.asarray(F, dtype=float)
    mu, sd = F[tr].mean(axis=0), F[tr].std(axis=0)
    ok = sd > 1e-12
    if ok.sum() == 0:
        return np.zeros(Y.shape[1])
    F = (F[:, ok] - mu[ok]) / sd[ok]
    Yc = Y - Y[tr].mean(axis=0)
    ev, V = np.linalg.eigh(F[tr].T @ F[tr])
    ev = np.maximum(ev, 0.0)
    VAY = V.T @ (F[tr].T @ Yc[tr])
    best_val = np.full(Y.shape[1], np.inf)
    test_at_best = np.ones(Y.shape[1])
    for r in RIDGES:
        W = V @ (VAY / (ev + r * ntr)[:, None])
        e_va = np.mean((Yc[va] - F[va] @ W) ** 2, axis=0) / np.var(Y[va], axis=0)
        e_te = np.mean((Yc[te] - F[te] @ W) ** 2, axis=0) / np.var(Y[te], axis=0)
        upd = e_va < best_val
        best_val[upd] = e_va[upd]
        test_at_best[upd] = e_te[upd]
    return np.clip(1.0 - test_at_best, 0.0, 1.0)


def feature_correlation(F, x, edges):
    """Disorder-averaged correlation of features at two inputs, binned by |x - x'|:
    c(D) = <f_i(x) f_i(x')> / <f_i^2>, averaged over features i and pairs with |x - x'| in the bin."""
    F = np.asarray(F, dtype=float)
    G = F @ F.T / F.shape[1]
    dx = np.abs(x[:, None] - x[None, :])
    iu = np.triu_indices(len(x), k=1)
    idx = np.digitize(dx[iu], edges) - 1
    good = (idx >= 0) & (idx < len(edges) - 1)
    num = np.bincount(idx[good], weights=G[iu][good], minlength=len(edges) - 1)
    cnt = np.bincount(idx[good], minlength=len(edges) - 1)
    return num / np.maximum(cnt, 1) / np.mean(np.diag(G))


# ---------------------------------------------------------------- capacity at fixed read-out noise
def wiring(seed, g, P):
    """Random parents of generation g+1 in a pool of size P (same for every temperature)."""
    return np.random.default_rng([*seed, 77, g]).integers(0, P, size=(P, 4, 2))


def pool_columns(seed, P, depth, T, visit, batch_cols, J0=0.0):
    """Pool of P couplings, J ~ N(J0, 1) from `seed`, evolved at the temperatures T (1-d array) in batches
    of `batch_cols` consecutive temperatures. After every generation g = 1..depth calls
    visit(g, i, K) with K of shape (b, P): couplings at temperatures T[i:i+b]."""
    J = J0 + np.random.default_rng([*seed, 1]).standard_normal(P)
    wires = [wiring(seed, g, P) for g in range(depth)] if P * depth <= 2 ** 22 else None
    for i in range(0, len(T), batch_cols):
        K = J[None, :] / np.asarray(T[i:i + batch_cols])[:, None]
        for g in range(depth):
            K = combine(K[:, wires[g] if wires is not None else wiring(seed, g, P)])
            visit(g + 1, i, K)


def noisy_capacity(F, s):
    """Total capacity at read-out noise s (array). F: features (N inputs, M features).
    Each feature is read with independent additive noise of variance s^2. The best linear read-out of
    a zero-mean target y explains the fraction c^T (S + s^2)^-1 c / <y^2>, c = <f y>, S = covariance
    of the centred features. Summed over a complete orthonormal set of zero-mean targets this is
    tr[S (S + s^2)^-1] = sum_j m_j / (m_j + s^2), m_j the eigenvalues of S (Parseval)."""
    F = np.asarray(F, dtype=float)
    Fc = F - F.mean(axis=0)
    m = np.maximum(np.linalg.eigvalsh(Fc.T @ Fc / F.shape[0]), 0.0)
    return np.array([np.sum(m / (m + si ** 2)) for si in np.atleast_1d(s)])


def step_spectrum(k, a):
    """Mean over slopes a of the power spectrum of one rounded step tanh(a (x - x0)):
    |FT of the step|^2 = pi^2 / (a^2 sinh^2(pi k / (2 |a|))) (-> 4 / k^2 for k << |a|),
    times the Rice weight |a|. k: (nk,), a: (na,). Returns (nk,): E_a[pi^2 / (|a| sinh^2(pi k / 2|a|))]."""
    a = np.abs(np.asarray(a, dtype=float))[None, :]
    t = np.pi * np.asarray(k, dtype=float)[:, None] / (2.0 * a)
    e = np.exp(-2.0 * np.minimum(t, 350.0))
    return np.mean(np.pi ** 2 / a * 4.0 * e / np.maximum(1.0 - e, 1e-300) ** 2, axis=1)


def sign_kernel_correction(q, tau, S, tau_max=6.0, q_max=40.0, dt=0.002):
    """Cosine transform 2 int_0^inf D(tau) cos(q tau) dtau of D = S - exp(-2 tau), for a sign kernel S
    measured at the points tau (increasing; S = 1 at tau = 0 is added, S = 0 beyond the last point or
    beyond tau_max). The correction is set to zero for q > q_max, where the Poisson form
    4 / (q^2 + 4) already equals the universal tail 4 / q^2 within 0.3 % and the transform of a
    tabulated function is not reliable."""
    from scipy.interpolate import PchipInterpolator
    tau = np.asarray(tau, dtype=float); S = np.asarray(S, dtype=float)
    keep = tau <= tau_max
    t = np.concatenate([[0.0], tau[keep]]); D = np.concatenate([[0.0], S[keep] - np.exp(-2.0 * tau[keep])])
    grid = np.arange(0.0, tau_max + dt, dt)
    Dg = np.where(grid <= t[-1], PchipInterpolator(t, D)(np.minimum(grid, t[-1])), -np.exp(-2.0 * grid))
    wt = np.full(len(grid), dt); wt[0] = wt[-1] = 0.5 * dt
    qf = np.ravel(np.asarray(q, dtype=float))
    out = np.zeros(len(qf))
    sel = qf <= q_max
    for i in range(0, int(sel.sum()), 256):
        qq = qf[sel][i:i + 256]
        out[np.flatnonzero(sel)[i:i + 256]] = 2.0 * np.cos(qq[:, None] * grid[None, :]) @ (Dg * wt)
    return out.reshape(np.shape(q))


class CrossingSpectrum:
    """Spectrum of sign-like features from their zero-crossing statistics.
    nodes: list of (weight w, input density mu, density of K at zero pK0, slopes dK/dx at K ~ 0).
    Each feature is modelled as a sequence of rounded steps tanh(a (x - x0)) at its zero crossings.
    Crossing rate (Kac-Rice): nu = pK0 E|a|.  Spectral density per unit x:
        S(k; x) = pK0 E[pi^2 / (|a| sinh^2(pi k / 2|a|))] * low(k / nu),
    the first factor being the shot noise of independent rounded steps (-> 4 nu / k^2 for nu << k << |a|).
    low = 1: shot noise only.  low(q) = q^2 / (q^2 + 4): crossings form a Poisson process, kernel
    exp(-2 nu |x - x'|) at separations above the step width (random telegraph signal).
    kernel = (tau, S): measured sign kernel S(tau), tau = nu |x - x'|; then
    low(q) = (q^2 / 4) FT[S](q), written as the Poisson form plus the transform of S - exp(-2 tau).
    df(kappa) = int dx int dk/(2 pi) mu S / (mu S + kappa): number of modes above kappa."""

    def __init__(self, nodes, poisson=True, nk=600, kernel=None):
        self.w = np.array([n[0] for n in nodes]); self.mu = np.array([n[1] for n in nodes])
        amax = max(np.max(np.abs(n[3])) for n in nodes)
        self.nu = np.array([n[2] * np.mean(np.abs(n[3])) for n in nodes])
        self.k = np.geomspace(1e-5 * np.min(self.nu), 60.0 * amax, nk)
        self.muS = np.array([n[1] * n[2] * step_spectrum(self.k, n[3]) for n in nodes])   # (node, nk)
        if poisson:
            q2 = (self.k[None, :] / self.nu[:, None]) ** 2
            low = q2 / (q2 + 4.0)
            if kernel is not None:                       # measured sign kernel instead of exp(-2 tau)
                low = np.maximum(low + 0.25 * q2 * sign_kernel_correction(np.sqrt(q2), *kernel), 0.0)
            self.muS *= low
        self.poisson = poisson
        self.Z = float(np.sum(self.w * self.nu))                                          # crossings per feature
        self.Zeff = float(np.sum(self.w * np.sqrt(self.mu * self.nu)) ** 2)
        # single steps, for the equivalent with unequal step slopes (capacity_steps)
        nq = 100
        self.step_a, self.step_w, self.step_P = [], [], []
        for n in nodes:
            a = np.sort(np.abs(np.asarray(n[3], dtype=float)))
            a = a[:len(a) // nq * nq].reshape(nq, -1).mean(axis=1)                        # nq slope classes
            t = np.pi * self.k[None, :] / (2.0 * a[:, None])
            e = np.exp(-2.0 * np.minimum(t, 350.0))
            Pk = np.pi ** 2 / a[:, None] ** 2 * 4.0 * e / np.maximum(1.0 - e, 1e-300) ** 2  # power of one step
            self.step_a.append(a); self.step_w.append(a / a.sum()); self.step_P.append(Pk)
        self.step_P = np.array(self.step_P)                                               # (node, nq, nk)
        if poisson:
            self.step_P = self.step_P * low[:, None, :]
        self.step_w = np.array(self.step_w)                                               # crossing weights

    def df(self, kappa):
        f = self.muS / (self.muS + kappa)                                                 # (node, nk)
        integ = np.sum(0.5 * (f[:, 1:] * self.k[1:] + f[:, :-1] * self.k[:-1]) * np.diff(np.log(self.k)), axis=1)
        integ += f[:, 0] * self.k[0]                                                      # k below the grid
        return float(np.sum(self.w * integ) / np.pi)

    def capacity(self, M, s, profile=True, centre=False):
        """Integrated mode capture for the common or count-dependent covariance."""
        return self.profile_solution(M, s, profile, centre)[1]

    def profile_solution(self, M, s, profile=True, centre=False):
        """Capacity of M features at read-out noise s from the deterministic equivalent of the sample
        covariance (leave-one-out argument):  C = df(a / g), a = s^2 / M,
            g = E_j[t_j / (1 + t_j th)],  th = C / (M g),
        t_j = j / Z the relative variance of a feature with j crossings, j ~ Poisson(Z) (profile=True),
        or t = 1 for all features (profile=False), which gives s^2 / M = kappa (1 - C / M).
        centre=True removes the lowest mode from the mode count (see capacity_steps)."""
        a = s * s / M
        if profile:
            jmax = int(self.Z + 12.0 * np.sqrt(self.Z) + 25)
            j = np.arange(jmax + 1)
            logp = j * np.log(self.Z) - self.Z - np.cumsum(np.concatenate([[0.0], np.log(np.arange(1, jmax + 1))]))
            pj = np.exp(logp); t = j / self.Z
        else:
            pj = np.array([1.0]); t = np.array([1.0])

        lam0 = float(np.sum(self.w * self.mu * self.muS[:, 0]))

        def resid(lg):
            g = np.exp(lg); C = self.df(a / g)
            if centre:
                C -= 0.5 * g * lam0 / (g * lam0 + a)
            th = C / (M * g)
            return g - np.sum(pj * t / (1.0 + t * th)), C
        hi = 0.0                                             # g = 1 is the weak-noise-free limit: resid >= 0
        lo = hi - 1.0
        while resid(lo)[0] > 0 and lo > -40:
            hi, lo = lo, lo - 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if resid(mid)[0] > 0:
                hi = mid
            else:
                lo = mid
        root = 0.5 * (lo + hi)
        return np.exp(root), resid(root)[1]


    def capacity_steps(self, M, s, centre=True, iters=400):
        """Capacity of M features at read-out noise s when steps of different slope are kept apart.
        A step of slope a at node m has
            th(a, m) = (1 / M) int dk/(2 pi) mu P_a(k) / (w_m(k) + s^2 / M),
        and the effective spectrum is
            w_m(k) = mu nu_m sum_a pi_a P_a(k) g(th(a, m)),   g(th) = sum_j Pois(j; Z) / (1 + th + j thbar),
        pi_a the distribution of slopes at zeros (weight |a|), thbar the mean of th over zeros (the other
        j steps of the same feature are replaced by their mean). C = int dx int dk/(2 pi) w / (w + s^2 / M).
        With equal th for all steps this reduces to capacity(profile=True).
        centre=True: targets and features have zero mean, so the modes are k_j = j pi / L with j >= 1 and
        every sum over modes is the k-integral minus half its integrand at k = 0 (Euler-Maclaurin). This is
        applied to th and to C inside the self-consistent equations (uniform-window form of the term)."""
        a_reg = s * s / M
        k = self.k
        wk = np.zeros_like(k)                                                             # trapezoid weights in ln k
        dl = np.diff(np.log(k)); wk[1:] += 0.5 * k[1:] * dl; wk[:-1] += 0.5 * k[:-1] * dl
        jmax = int(self.Z + 12.0 * np.sqrt(self.Z) + 25)
        j = np.arange(jmax + 1)
        pj = np.exp(j * np.log(self.Z) - self.Z - np.cumsum(np.concatenate([[0.0], np.log(np.arange(1, jmax + 1))])))
        nodew = self.w * self.nu / np.sum(self.w * self.nu)                               # share of zeros per node
        P = self.step_P * self.mu[:, None, None]                                          # mu P_a(k)
        th = np.full(self.step_w.shape, 1e-3)
        for it in range(iters):
            thbar = float(np.sum(nodew[:, None] * self.step_w * th))
            g = np.sum(pj[None, None, :] / (1.0 + th[:, :, None] + j[None, None, :] * thbar), axis=2)
            w = self.nu[:, None] * np.sum((self.step_w * g)[:, :, None] * P, axis=1)      # (node, nk)
            den = w + a_reg
            new = (np.sum(P / den[:, None, :] * wk[None, None, :], axis=2) + P[:, :, 0] / den[:, None, 0] * k[0]) / (np.pi * M)
            if centre:
                new = new - 0.5 * self.mu[:, None] * P[:, :, 0] / den[:, None, 0] / M
            if np.max(np.abs(new - th) / (new + 1e-12)) < 1e-7:
                th = new
                break
            th = 0.5 * th + 0.5 * new
        f = w / (w + a_reg)
        integ = np.sum(f * wk[None, :], axis=1) + f[:, 0] * k[0]
        C = float(np.sum(self.w * integ) / np.pi)
        if centre:
            lam0 = float(np.sum(self.w * self.mu * w[:, 0]))
            C -= 0.5 * lam0 / (lam0 + a_reg)
        return C


def psi_cusp(u):
    """Closed form without rounding: C / M = (sqrt(u^2 + 4 u) - u) / 2, u = Z_eff / (M s^2)."""
    u = np.asarray(u, dtype=float)
    return 0.5 * (np.sqrt(u * u + 4.0 * u) - u)


def capacity_closed(Z, M, s):
    """Closed form for sharp steps that keeps the low wave numbers.
    A Poisson train of sharp steps has the kernel exp(-2 nu |x - x'|), spectrum 4 nu / (k^2 + 4 nu^2).
    The phase-space count of its modes above the level lam is, for a uniform input on a window of
    length 2 and a uniform rate (Z = 2 nu),  df(lam) = (Z / lam)^(1/2) (1 + lam Z)^(-1/2).
    With the deterministic equivalent  s^2 / M = lam (1 - C / M),  C = df(lam):
        C^2 s^2 (M - C + s^2 Z) = Z (M - C)^2 .
    Limits: C^2 s^2 = Z (M - C), i.e. C = M psi_cusp(Z / (M s^2)), for s^2 Z << M - C;
    C = M / (1 + s^2) for Z -> infinity. Returns the root in (0, M)."""
    from scipy.optimize import brentq
    Z, M, s = float(Z), float(M), float(s)
    return brentq(lambda C: C * C * s * s * (M - C + s * s * Z) - Z * (M - C) ** 2, 0.0, M)


def sharpness_ratio(Z, M, s, Kbar, c=0.66):
    """Ratio of the wave number at which a mode is half captured to the slope scale of the steps,
    for the closed form capacity_closed. With lam = s^2 / (M - C):
    mu P(k) = lam at k_h^2 = Z (1 / lam - Z) (zero if negative); the spectrum itself has the width
    2 nu = Z; the slope scale is A_n = nu Kbar / 0.33 = Z Kbar / 0.66 (crossing_statistics.py: nu / A_n = 0.33 / Kbar).
        rho = (k_h^2 + Z^2)^(1/2) / A_n = (0.66 / Kbar) max{1, [(M - C) / (s^2 Z)]^(1/2)} .
    Steps are sharp at the wave numbers that count if rho << 1."""
    C = capacity_closed(Z, M, s)
    return c / Kbar * max(1.0, np.sqrt((M - C) / (s * s * Z)))


# ---------------------------------------------------------------- temperature noise
def noise_weights(r, h, cut=5.0):
    """Gaussian of standard deviation r sampled on a grid of spacing h, truncated at `cut` standard
    deviations and normalised to sum 1. Index 0 of the result is the offset -L, L = ceil(cut r / h)."""
    L = int(np.ceil(cut * r / h))
    j = np.arange(-L, L + 1)
    g = np.exp(-0.5 * (j * h / r) ** 2)
    return g / g.sum()


def precision_bound(r, N=8192, cut=5.0):
    """Upper bound on the capacity of ANY set of features read linearly when all of them see the input
    x (uniform on N grid points of [-1, 1]) only through x' = x + r eta, eta ~ N(0, 1):
    sum of the squared canonical correlations of (x, x') without the trivial one,
        sum_{a,b} P(a, b)^2 / (p(a) p'(b)) - 1        (chi-square information).
    Evaluated for the same discrete noise that the measurement uses (noise_weights)."""
    g = noise_weights(r, 2.0 / N, cut)
    pp = np.convolve(np.ones(N), g) / N                       # p'(b)
    num = np.convolve(np.ones(N), g ** 2) / N                 # sum_a P(a, b)^2 / p(a)
    return float(np.sum(num / pp)) - 1.0


def precision_spectrum(r, N=8192, cut=5.0):
    """Squared canonical correlations rho_j^2 of the intended input x (uniform on N grid points) and the
    actual input x' = x + r eta, for the discrete noise of noise_weights; descending, without the
    trivial one (constants). Their sum is precision_bound(r, N); the sum of the M largest bounds the
    capacity of any M features under a common input error.
    Eigenvalues of Q Q^T, Q(a, b) = P(a, b) / sqrt(p(a) p'(b))."""
    g = noise_weights(r, 2.0 / N, cut)
    L = (len(g) - 1) // 2
    pp = np.convolve(np.ones(N), g) / N
    Q = np.zeros((N, N + 2 * L))
    for a in range(N):
        Q[a, a:a + 2 * L + 1] = g / np.sqrt(N * pp[a:a + 2 * L + 1])
    ev = np.linalg.eigvalsh(Q @ Q.T)[::-1]
    return np.clip(ev[1:], 0.0, 1.0)


def target_ceiling(Y, r, N, cut=5.0):
    """Largest fraction of each zero-mean target y(x) (columns of Y, x on the N grid points) that any
    function of the actual input x' = x + r eta can explain: <E[y | x']^2> / <y^2>."""
    g = noise_weights(r, 2.0 / N, cut)
    pp = np.convolve(np.ones(N), g)
    out = np.zeros(Y.shape[1])
    for j in range(Y.shape[1]):
        num = np.convolve(Y[:, j], g)
        out[j] = np.sum(num ** 2 / pp) / np.sum(Y[:, j] ** 2)
    return out


def precision_bound_continuum(r):
    """The same bound for continuous x and Gaussian noise:
    (1 / (2 r sqrt(pi))) int dx' W_{r/sqrt 2}(x') / W_r(x') - 1,  W_c(x') = P(|x' + c eta| < 1);
    -> 1 / (r sqrt(pi)) + const for r << 1."""
    from scipy.special import erf, erfc
    x = np.linspace(-1.0 - 12.0 * r, 1.0 + 12.0 * r, 400001)

    def W(c):
        return 0.5 * (erf((x + 1.0) / (c * np.sqrt(2.0))) - erf((x - 1.0) / (c * np.sqrt(2.0))))
    num, den = W(r / np.sqrt(2.0)), W(r)
    ratio = np.where(den > 1e-280, num / np.maximum(den, 1e-300), 0.0)
    return float(np.sum(0.5 * (ratio[1:] + ratio[:-1]) * np.diff(x)) / (2.0 * r * np.sqrt(np.pi))) - 1.0


class NoisyTemperature:
    """Exact (population) second moments of features under temperature-setting noise.
    Fg: features on an extended grid of equal spacing, shape (N + 2 pad, M); the inputs x are the rows
    pad .. pad + N - 1 with equal weight. The actual temperature of a presentation corresponds to the
    row a + j, j drawn from noise_weights (half-width at most pad).
      moments(g) -> (Gp, B):
        Gp = covariance of f(x') over inputs and noise;
        B  = covariance over the inputs of E[f(x') | x] (the noise-averaged features).
    Law of total covariance: Gp - B = E_x Cov(f(x') | x) >= 0."""

    def __init__(self, Fg, pad):
        self.Fg = np.asarray(Fg, dtype=float)
        self.pad, self.Ng = pad, self.Fg.shape[0]
        self.N = self.Ng - 2 * pad
        self.Fh = np.fft.rfft(self.Fg, axis=0)
        self.win = np.zeros(self.Ng); self.win[pad:pad + self.N] = 1.0

    def smooth(self, g):
        L = (len(g) - 1) // 2
        assert L <= self.pad, "noise kernel wider than the padding"
        ker = np.zeros(self.Ng); ker[:L + 1] = g[L:]; ker[self.Ng - L:] = g[:L]
        H = np.fft.rfft(ker)
        return np.fft.irfft(self.Fh * H[:, None], n=self.Ng, axis=0)[self.pad:self.pad + self.N]

    def moments(self, g):
        L = (len(g) - 1) // 2
        Fs = self.smooth(g)
        pp = np.convolve(self.win, g, mode="same") / self.N
        lo, hi = self.pad - L, self.pad + self.N + L
        Fw = self.Fg[lo:hi]
        mu = pp[lo:hi] @ Fw
        Gp = (Fw * pp[lo:hi, None]).T @ Fw - np.outer(mu, mu)
        Fs = Fs - mu
        B = Fs.T @ Fs / self.N
        return Gp, B


def noise_capacity_blocks(Gp, B, Ms, s_values):
    """Capacity with temperature noise and read-out noise s, averaged over disjoint blocks of M features.
    Target: any zero-mean function y(x) of the intended input; read-out: linear in the noisy features.
    Explained fraction c^T (Sigma + s^2)^-1 c / <y^2>, c = <E[f | x] y>; summed over a complete set of
    targets: tr[(Sigma + s^2)^-1 B].
      common noise (one temperature error for all features):   Sigma = Gp;
      independent noise (one error per feature):                Sigma = B + diag(Gp - B).
    Returns (common, independent), each of shape (len(Ms), len(s_values))."""
    s2 = np.asarray(s_values, dtype=float) ** 2
    out = np.zeros((2, len(Ms), len(s2)))
    for iM, M in enumerate(Ms):
        nb = Gp.shape[0] // M
        for j in range(nb):
            sl = slice(j * M, (j + 1) * M)
            Gb, Bb = Gp[sl, sl], B[sl, sl]
            for which, Sig in enumerate((Gb, Bb + np.diag(np.diag(Gb) - np.diag(Bb)))):
                m, V = np.linalg.eigh(Sig)
                m = np.maximum(m, 0.0)
                d = np.maximum(np.einsum("ij,ij->j", V, Bb @ V), 0.0)
                out[which, iM] += np.sum(d[None, :] / (m[None, :] + s2[:, None]), axis=1)
        out[:, iM] /= nb
    return out[0], out[1]


def _steps_solve(sp, P, extra, M, s, iters=400):
    """Self-consistent effective spectrum of capacity_steps(centre=False) for step powers P (node, a, k),
    with an additional feature-dependent noise: a step (node, a) adds extra[node, a] (in units of s^2)
    to the noise variance of its feature. Returns (w, wk): w (node, nk), wk integration weights."""
    a_reg = s * s / M
    k = sp.k
    wk = np.zeros_like(k)
    dl = np.diff(np.log(k)); wk[1:] += 0.5 * k[1:] * dl; wk[:-1] += 0.5 * k[:-1] * dl
    jmax = int(sp.Z + 12.0 * np.sqrt(sp.Z) + 25)
    j = np.arange(jmax + 1)
    pj = np.exp(j * np.log(sp.Z) - sp.Z - np.cumsum(np.concatenate([[0.0], np.log(np.arange(1, jmax + 1))])))
    nodew = sp.w * sp.nu / np.sum(sp.w * sp.nu)
    ebar = float(np.sum(nodew[:, None] * sp.step_w * extra))
    th = np.full(sp.step_w.shape, 1e-3)
    for it in range(iters):
        thbar = float(np.sum(nodew[:, None] * sp.step_w * th))
        g = np.sum(pj[None, None, :] / (1.0 + th[:, :, None] + extra[:, :, None] + j[None, None, :] * (thbar + ebar)), axis=2)
        w = sp.nu[:, None] * np.sum((sp.step_w * g)[:, :, None] * P, axis=1)
        den = w + a_reg
        new = (np.sum(P / den[:, None, :] * wk[None, None, :], axis=2) + P[:, :, 0] / den[:, None, 0] * k[0]) / (np.pi * M)
        if np.max(np.abs(new - th) / (new + 1e-12)) < 1e-7:
            th = new
            break
        th = 0.5 * th + 0.5 * new
    return w, wk


def capacity_temperature_noise(sp, M, s, r):
    """Capacity of M features at read-out noise s when the input is set with an error of standard
    deviation r (in units of x). sp: CrossingSpectrum of the noise-free features (nodes in x).
    Leading order (mode sums as integrals), nothing fitted.
      common noise:       C = int dx int dk/(2 pi) exp(-r^2 k^2) w0 / (w0 + s^2/M),
                          w0 the effective spectrum of capacity_steps(centre=False);
      independent noise:  every step is smoothed, P_a(k) -> P_a(k) exp(-r^2 k^2), and the power removed,
                          V_a = mu int dk/(2 pi) P_a(k) (1 - exp(-r^2 k^2)), is noise of its feature:
                          g = sum_j Pois(j; Z) / (1 + th + V_a/s^2 + j (thbar + Vbar/s^2)).
    Returns (C_common, C_independent, capture): capture = C_common r sqrt(pi) is C_common divided by
    the same integral with complete features (w0 -> infinity), 2 int dk/(2 pi) exp(-r^2 k^2). Where the
    captured fraction of a mode does not depend on k below 1/r, the capacity is exactly
    capture * precision_bound(r) (the exact count of resolvable modes instead of the integral)."""
    a_reg = s * s / M
    k = sp.k
    damp = np.exp(-np.minimum((r * k) ** 2, 700.0))
    P0 = sp.step_P * sp.mu[:, None, None]
    w0, wk = _steps_solve(sp, P0, np.zeros(sp.step_w.shape), M, s)
    f = w0 / (w0 + a_reg)
    Cc = float(np.sum(sp.w * (np.sum(f * damp[None, :] * wk[None, :], axis=1) + f[:, 0] * k[0])) / np.pi)
    V = np.sum(P0 * ((1.0 - damp) * wk)[None, None, :], axis=2) / np.pi
    w1, _ = _steps_solve(sp, P0 * damp[None, None, :], V / (s * s), M, s)
    f = w1 / (w1 + a_reg)
    Ci = float(np.sum(sp.w * (np.sum(f * wk[None, :], axis=1) + f[:, 0] * k[0])) / np.pi)
    return Cc, Ci, Cc * r * np.sqrt(np.pi)


# ---------------------------------------------------------------- single targets
def tone_capture(sp, M, s, r=0.0):
    """Predicted fraction of a target cos(k x + phase) that M features explain at read-out noise s.
    In the effective operator of capacity_steps the capacity is the phase-space integral of
    w / (w + s^2 / M); a tone of wave number k is spread evenly over the window and sharp in k, so its
    explained fraction is the average of that ratio over the input density at fixed k. With a common
    input error r the tone itself is damped by exp(-r^2 k^2 / 2) before it reaches the read-out, hence
    the factor exp(-r^2 k^2).
    Returns (k, fraction) on the wave-number grid of sp."""
    P0 = sp.step_P * sp.mu[:, None, None]
    w0, _ = _steps_solve(sp, P0, np.zeros(sp.step_w.shape), M, s)
    f = w0 / (w0 + s * s / M)
    frac = np.sum((sp.w * sp.mu)[:, None] * f, axis=0) / np.sum(sp.w * sp.mu)
    return sp.k, frac * np.exp(-np.minimum((r * sp.k) ** 2, 700.0))


# ---------------------------------------------------------------- other lattices and bond distributions
# A hierarchical lattice (b, p): every bond is replaced by p parallel branches of b bonds in series
# (b p bonds, length factor b, dimension d = 1 + ln p / ln b). The functions above are for the
# lattice (2, 4) with Gaussian bonds; with (2, 4) and "gauss" the ones below give the same numbers
# (checked in models_statistics.py).
DISTRIBUTIONS = ("gauss", "bimodal", "uniform", "laplace")


def draw_couplings(rng, size, dist="gauss"):
    """Bonds of zero mean and unit variance: N(0, 1); +-1 with equal probability; uniform on
    [-sqrt 3, sqrt 3]; Laplace (two-sided exponential) of scale 1 / sqrt 2."""
    if dist == "gauss":
        return rng.standard_normal(size)
    if dist == "bimodal":
        return 2.0 * rng.integers(0, 2, size=size) - 1.0
    if dist == "uniform":
        return (rng.random(size) - 0.5) * np.sqrt(12.0)
    if dist == "laplace":
        return rng.laplace(0.0, np.sqrt(0.5), size)
    raise ValueError(dist)


def combine_g(K):
    """One RG step on a (b, p) lattice. K[..., a, s]: bond s (0..b-1) of branch a (0..p-1).
    Bonds in series: tanh K' = prod_s tanh K_s, built pairwise with the stable form of `combine`;
    branches add."""
    if K.shape[-1] == 2:
        a, b = K[..., 0], K[..., 1]
        return 0.5 * np.sum(logcosh(a + b) - logcosh(a - b), axis=-1)
    c = K[..., 0]
    for j in range(1, K.shape[-1]):
        d = K[..., j]
        c = 0.5 * (logcosh(c + d) - logcosh(c - d))
    return np.sum(c, axis=-1)


def check_unit_g(b, p, trials=10, seed=0):
    """Max |tanh K' - <s s'>| between `combine_g` and a brute-force trace of one (b, p) unit
    (p (b - 1) internal spins; use small units only)."""
    r = np.random.default_rng(seed)
    worst = 0.0
    nin = p * (b - 1)
    for _ in range(trials):
        K = r.standard_normal((p, b)) * r.uniform(0.2, 3.0)
        z = {}
        for s, sp in itertools.product((-1, 1), repeat=2):
            tot = 0.0
            for mid in itertools.product((-1, 1), repeat=nin):
                e = 0.0
                for a in range(p):
                    chain = (s,) + mid[a * (b - 1):(a + 1) * (b - 1)] + (sp,)
                    e += sum(K[a, j] * chain[j] * chain[j + 1] for j in range(b))
                tot += np.exp(e)
            z[s, sp] = tot
        corr = (z[1, 1] + z[-1, -1] - z[1, -1] - z[-1, 1]) / sum(z.values())
        worst = max(worst, abs(corr - np.tanh(combine_g(K))))
    return worst


def wiring_g(seed, g, P, b, p):
    """Random parents of generation g+1 in a pool of size P; equals `wiring` for (b, p) = (2, 4)."""
    return np.random.default_rng([*seed, 77, g]).integers(0, P, size=(P, p, b))


def pool_columns_g(seed, P, depth, T, visit, batch_cols, lattice=(2, 4), dist="gauss"):
    """`pool_columns` for a (b, p) lattice and a bond distribution of DISTRIBUTIONS (zero mean, unit
    variance). After every generation g = 1..depth calls visit(g, i, K), K of shape (batch, P)."""
    b, p = lattice
    J = draw_couplings(np.random.default_rng([*seed, 1]), P, dist)
    wires = [wiring_g(seed, g, P, b, p) for g in range(depth)] if P * depth * b * p <= 2 ** 25 else None
    for i in range(0, len(T), batch_cols):
        K = J[None, :] / np.asarray(T[i:i + batch_cols])[:, None]
        for g in range(depth):
            K = combine_g(K[:, wires[g] if wires is not None else wiring_g(seed, g, P, b, p)])
            visit(g + 1, i, K)


def tree_block_g(rng, depth, T, keep, lattice=(2, 4), dist="gauss", batch_elems=6_000_000):
    """Exact generation-`depth` block of a (b, p) lattice with (b p)^depth independent bonds, at the
    temperatures T (N,). Returns {level: K array (N, c)}, c = min(keep, (b p)^(depth - level)): the first
    c sub-blocks of that level (disjoint bonds). The whole block is held in memory: (b p)^depth bonds."""
    b, p = lattice
    N = len(T)
    J = draw_couplings(rng, (b * p) ** depth, dist)
    out = {lev: np.empty((N, min(keep, (b * p) ** (depth - lev)))) for lev in range(1, depth + 1)}
    step = max(1, batch_elems // len(J))
    for i in range(0, N, step):
        K = J[None, :] / T[i:i + step, None]
        for lev in range(1, depth + 1):
            K = combine_g(K.reshape(K.shape[0], -1, p, b))
            out[lev][i:i + step] = K[:, :out[lev].shape[1]]
    return out


def critical_temperature_g(lattice=(2, 4), dist="gauss", P=1 << 18, seed=5, iters=12, gens=80, lo=0.05, hi=8.0):
    """Bisection on the flow of the pool: the width of K grows without bound (spin glass) or shrinks
    to zero (paramagnet). Returns (lo, hi); (nan, nan) if the flow at `lo` does not go to the spin glass
    (no spin-glass phase above that temperature)."""
    b, p = lattice

    def to_sg(T):
        r = np.random.default_rng([seed, b, p])
        K = draw_couplings(r, P, dist) / T
        for _ in range(gens):
            K = combine_g(K[r.integers(0, P, (P, p, b))])
            s = K.std()
            if s > 200:
                return True
            if s < 1e-3:
                return False
        return None
    if to_sg(lo) is not True:
        return np.nan, np.nan
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        f = to_sg(mid)
        if f is None:
            break
        lo, hi = (mid, hi) if f else (lo, mid)
    return lo, hi
