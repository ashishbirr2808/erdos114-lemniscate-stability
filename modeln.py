"""Blow-up model deficit for degree n near z^n + 1:
D(Q, beta) = int_R [ |y|^{-(n-1)/n} - sum_{Q(zeta)=beta+iy} 1/|Q'(zeta)| ] dy,  Q = zeta^n + a_{n-2} zeta^{n-2} + ... + a_1 zeta."""
import numpy as np, warnings
from scipy.integrate import quad
warnings.filterwarnings("ignore")
def Dmodel_n(coeffs, beta):
    n = len(coeffs) + 1                         # coeffs = [a_{n-2}, ..., a_1]
    poly = np.array([1, 0] + list(coeffs) + [0], dtype=complex)
    dpoly = np.polyder(poly)
    crit = np.roots(dpoly); cv = np.polyval(poly, crit)
    def f(y):
        p = poly.copy(); p[-1] -= beta + 1j * y
        z = np.roots(p)
        return abs(y) ** (-(n - 1) / n) - np.sum(1 / np.abs(np.polyval(dpoly, z)))
    pts = sorted(set([0.0] + [float(v.imag) for v in cv]))
    edges = [-np.inf] + pts + [np.inf]
    return sum(quad(f, lo, hi, limit=400, epsabs=1e-9, epsrel=1e-9)[0] for lo, hi in zip(edges[:-1], edges[1:]) if hi > lo)
if __name__ == "__main__":
    print("n=3 check (alpha=1,beta=0):", Dmodel_n([1.0], 0.0), "expect 0.938307")
    rng = np.random.default_rng(3); rows = []
    for _ in range(1500):
        a2 = complex(*rng.normal(size=2)); a1 = complex(*rng.normal(size=2)); be = rng.normal()
        s = max(abs(a2) ** 0.5, abs(a1) ** (1 / 3), abs(be) ** 0.25)   # homogeneous scale
        a2, a1, be = a2 / s ** 2, a1 / s ** 3, be / s ** 4
        rows.append((Dmodel_n([a2, a1], be), a2, a1, be))
    rows.sort(key=lambda x: x[0])
    print("n=4: min over 1500 random normalised directions:")
    for d, a2, a1, be in rows[:5]:
        print("  D=%.5f  a2=%s  a1=%s  beta=%.3f" % (d, np.round(a2, 3), np.round(a1, 3), be))
