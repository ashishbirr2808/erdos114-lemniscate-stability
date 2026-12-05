"""Length of the lemniscate {|p(z)| = 1} for monic polynomials.

L(p) = int_0^{2pi} sum_{p(z)=e^{i t}} 1/|p'(z)| dt   (coarea / change of variables w = p(z)).
For p with all critical values strictly inside the unit disc the integrand is smooth and
periodic, so the trapezoid rule converges geometrically.
"""
import numpy as np


def roots_batch(coeffs_lowfirst, w):
    """Roots of z^n + c_{n-1} z^{n-1} + ... + c_0 - w for each w (vectorised companion eig)."""
    n = len(coeffs_lowfirst)
    M = np.zeros((len(w), n, n), dtype=complex)
    M[:, 1:, :-1] = np.eye(n - 1)
    c = np.array(coeffs_lowfirst, dtype=complex)
    M[:, :, -1] = -c[None, :]
    M[:, 0, -1] += w
    return np.linalg.eigvals(M)


def length(coeffs_lowfirst, m=4096):
    """coeffs_lowfirst = [c_0, ..., c_{n-1}] of monic p."""
    n = len(coeffs_lowfirst)
    t = 2 * np.pi * (np.arange(m) + 0.5) / m
    w = np.exp(1j * t)
    Z = roots_batch(coeffs_lowfirst, w)
    dp = n * Z ** (n - 1)
    for k in range(1, n):
        dp = dp + k * coeffs_lowfirst[k] * Z ** (k - 1)
    return (2 * np.pi / m) * np.sum(1.0 / np.abs(dp))


def cubic(a, b, m=4096):
    return length([b, a, 0.0], m)


if __name__ == "__main__":
    for m in [1024, 4096, 16384, 65536]:
        print(m, cubic(0, -1, m), length([-1, 0], m))
