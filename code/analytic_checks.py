"""Analytic and small numerical evaluations of quantities quoted in the paper. No random numbers.
 A. Channel ceiling: the edge constant c1, and the exact integral for C_max(r) against its expansion
    1 / (r sqrt(pi)) - 0.3093.
 B. Closed forms of the sharp-step capacity (values only): M Psi(Z / (M s^2)), the cubic
    C^2 s^2 (M - C + s^2 Z) = Z (M - C)^2 and the ceiling M / (1 + s^2).
Run from code/ (a few seconds):  python analytic_checks.py | tee ../results/analytic_checks_log.txt
"""
import numpy as np
from scipy import integrate, optimize
from scipy.stats import norm

print("== A. Channel ceiling ==")
lr = lambda t: np.exp(norm.logcdf(np.sqrt(2)*t) - norm.logcdf(t))
c1 = integrate.quad(lr, -30, 0, limit=500)[0] + integrate.quad(lambda t: lr(t)-1, 0, 30, limit=500)[0]
print(f"c1 = {c1:.5f}; c1/sqrt(pi) - 1 = {c1/np.sqrt(np.pi)-1:.5f}")
def cmax(r, n=400001):                      # exact integral for Cmax by the trapezoid rule
    x = np.linspace(-1-7*r, 1+7*r, n)
    W = lambda c: norm.cdf((1-x)/c) - norm.cdf((-1-x)/c)
    return np.trapezoid(W(r/np.sqrt(2))/W(r), x)/(2*r*np.sqrt(np.pi)) - 1
for r in (0.003, 0.01, 0.03, 0.1, 0.3):
    c = cmax(r)
    print(f"r={r}: Cmax exact={c:.4f}  1/(r sqrt(pi))-0.3093={1/(r*np.sqrt(np.pi))-0.3093:.4f}")

print("== B. Closed forms of the sharp-step capacity ==")
Psi = lambda u: (np.sqrt(u*u+4*u)-u)/2
closed = lambda Z, M, s: optimize.brentq(lambda C: C*C*s*s*(M-C+s*s*Z)-Z*(M-C)**2, 1e-9, M-1e-9)
for Z, M, s in [(20.2, 1024, 0.2), (1310, 1024, 0.05), (1310, 1024, 0.2), (1310, 1024, 0.8)]:
    print(f"Z={Z} M={M} s={s}: M Psi={M*Psi(Z/(M*s*s)):.1f}  cubic={closed(Z, M, s):.1f}  M/(1+s^2)={M/(1+s*s):.1f}")
for M, r in [(64, 0.003), (64, 0.01)]:
    print(f"independent errors, M={M} r={r} (rM={r*M:.2f}): M Psi(sqrt(pi)/(2rM)) = {M*Psi(np.sqrt(np.pi)/(2*r*M)):.1f}")
