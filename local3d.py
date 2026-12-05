"""Rigorous local stability for monic cubics near z^3 + 1, uniformly in the perturbation direction.

p(z) = z^3 + a z + b, b > 0 (rotation), s = max(|a|^{1/2}, |1-b|^{1/3}), u = s^3,
alpha = a / s^2, beta = (1-b)/u,  max(|alpha|^{3/2}, |beta|) = 1.
With z = s zeta: p = u F + b, F = zeta^3 + alpha zeta, and
  Delta := (L* - l(p)) / s = (1/u) int_{-pi}^{pi} [ sigma_G(V) - sigma_F(V + beta) ] dt,  V = (e^{it} - 1)/u.
Inner |t| <= T u (y = t/u): V = (e^{iuy}-1)/u, Im V = sin(uy)/u, Re V = (cos(uy)-1)/u.
Outer: tail lemma (|alpha| <= 1) + perturbation bound for |V+beta|^{-2/3} - |V|^{-2/3}.
Symmetries: alpha -> omega alpha (omega^3 = 1), alpha -> conj(alpha); so arg alpha in [0, pi/3].
"""
import numpy as np
from flint import arb, acb, ctx
from rig import ball_hull

ctx.prec = 80
PI = arb.pi()


def disc_ball(c, rad):
    return acb(arb(c.real.mid(), (c.real.rad() + rad).upper()),
               arb(c.imag.mid(), (c.imag.rad() + rad).upper()))


def V_ball(Y, U):
    """Enclosure of V = (e^{iuy}-1)/u for y in Y, u in U (u >= 0):
    Re V = (cos(uy) - 1)/u in [-u y^2/2, 0],  Im V = sin(uy)/u in y [1 - (uy)^2/6, 1]."""
    ylo, yhi = float(Y.lower()), float(Y.upper())
    ym = arb(max(abs(ylo), abs(yhi)))
    um = arb(U.upper())
    re = ball_hull(0.0, 0.0) if um == 0 else arb(-(um * ym * ym / 4).upper() * 1, (um * ym * ym / 4).upper() * (1 + 1e-12))
    shrink = 1 - (um * ym) ** 2 / 6
    lo = Y.lower() * (shrink if ylo > 0 else 1)
    hi = Y.upper() * (shrink if yhi < 0 else 1)
    im = arb((arb(lo).lower() + arb(hi).upper()) / 2, ((arb(hi).upper() - arb(lo).lower()) / 2).upper() * (1 + 1e-12))
    return acb(re, im)


def N_upper(Wb, A, Cs):
    """Upper bound of sum sqrt|zeta^2 + 4 alpha/3| over roots of zeta^3 + alpha zeta = W, W in Wb, alpha in A.
    Cs: list of (c, v) critical point / value balls for the Rouche cluster bound."""
    best = None
    four3 = 4 * A / 3
    f = lambda z: arb(abs(z * z + four3).upper()).sqrt()
    for c, v in Cs:
        M = abs(Wb - v).upper(); cm = abs(c).lower()
        if not (cm > 0):
            continue
        rho0 = (arb(M) / (3 * cm)).sqrt()
        for fac in (1.02, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0):
            cand = arb((rho0 * fac).upper())
            if cand * cand * (3 * cm - cand) > M and cand < cm:
                val = arb((2 * f(disc_ball(c, cand)) + f(disc_ball(-2 * c, 2 * cand))).upper())
                if best is None or val < best:
                    best = val
                break
    w0 = complex(float(Wb.real.mid()), float(Wb.imag.mid()))
    a0 = complex(float(A.real.mid()), float(A.imag.mid()))
    zs = np.roots([1, 0, a0, -w0])
    Z = [acb(float(z.real), float(z.imag)) for z in zs]
    discs = []
    for k in range(3):
        P = Z[k] ** 3 + A * Z[k] - Wb
        den = arb(1)
        for j in range(3):
            if j != k:
                den *= abs(Z[k] - Z[j])
        if not (den > 0):
            return best
        discs.append([Z[k], arb((3 * abs(P) / den).upper()), 1])
    merged = True
    while merged and len(discs) > 1:
        merged = False
        for i in range(len(discs)):
            for j in range(i + 1, len(discs)):
                ci, ri, mi = discs[i]; cj, rj, mj = discs[j]
                if not (abs(ci - cj) > ri + rj):
                    c = (ci + cj) / 2
                    rr = max(float((abs(ci - c) + ri).upper()), float((abs(cj - c) + rj).upper()))
                    discs[i] = [c, arb(rr * (1 + 1e-12)), mi + mj]
                    del discs[j]; merged = True; break
            if merged:
                break
    tot = arb(0)
    for c, rad, m in discs:
        tot += m * f(disc_ball(c, rad))
    tot = arb(tot.upper())
    if best is None or tot < best:
        best = tot
    return best


def J_upper(lo, hi, P):
    """sup over y+ in ball P of int_lo^hi |y - y+|^{-1/2} dy (lo < hi arbs)."""
    plo, phi = arb(P.lower()), arb(P.upper())
    if phi <= lo:
        return arb((2 * ((hi - phi).sqrt() - (lo - phi).sqrt())).upper())
    if plo >= hi:
        return arb((2 * ((plo - lo).sqrt() - (plo - hi).sqrt())).upper())
    return arb((2 * (2 * (hi - lo)).sqrt()).upper())


def weight_upper(Y, U, beta, Cs, ymax):
    """Upper bound of int_Y dy / (3 sqrt(|W - v+| |W - v-|)), W = V(y) + beta."""
    lo, hi = arb(Y.lower()), arb(Y.upper())
    W = V_ball(Y, U) + acb(beta)
    ms = [abs(W - v).lower() for _, v in Cs]
    best = None
    if all(m > 0 for m in ms):
        best = arb(((hi - lo) / (3 * (ms[0] * ms[1]).sqrt())).upper())
    # one singular factor: |W - v| >= |Im W - Im v| >= (1 - eta) |y - y_v|, Im W = sin(uy)/u, y_v = g^{-1}(Im v)
    # mean value on hull(Y, y_v) with |y_v| <= 1: g'(y) = cos(uy) >= 1 - (u ym)^2/2
    ym = arb(max(abs(float(Y.lower())), abs(float(Y.upper())), 1.0))
    eta = (arb(U.upper()) * ym) ** 2 / 2
    for k in (0, 1):
        other = ms[1 - k]
        if not (other > 0):
            continue
        Iv = Cs[k][1].imag
        # |Im v| <= 1, and for |y| <= 1: |g(y) - y| <= u^2 |y|^3 / 6, so y_v in Im v +- u^2/5
        assert abs(Iv).upper() < 0.9
        wid = arb((arb(U.upper()) ** 2 / 5).upper())
        Pv = arb(Iv.mid(), (Iv.rad() + wid).upper())
        J = J_upper(lo, hi, Pv)
        cand = arb((J / (3 * ((1 - eta) * other).sqrt())).upper())
        if best is None or cand < best:
            best = cand
    return best


def crit(A):
    c = acb(0, 1) * (A / 3).sqrt()      # c^2 = -A/3; arg A in [0, pi/3] keeps A/3 off the branch cut
    return [(c, (2 * A / 3) * c), (-c, -(2 * A / 3) * c)]


def inner_upper(A, beta, U, T=50.0, ny=3000, q=1.02):
    """Upper bound of int_{-T}^{T} sigma_F(V(y) + beta) dy over alpha in A, beta in ball, u in U."""
    Cs = crit(A)
    sing = []
    for _, v in Cs:
        sing.append((float(v.imag.lower()) - float(U.upper()) ** 2 / 4 - 1e-9, float(v.imag.upper()) + float(U.upper()) ** 2 / 4 + 1e-9))
    cuts = set(np.linspace(-T, T, ny + 1).tolist())
    for a, b in sing:
        lo, hi = min(a, b), max(a, b); w = max(hi - lo, 1e-7); k = 0
        while w * q ** k < T:
            for c in (lo - w * q ** k, hi + w * q ** k):
                if -T < c < T:
                    cuts.add(c)
            k += 1
        cuts = {c for c in cuts if not (lo < c < hi)}
        cuts.update([lo, hi])
    k = 0
    while 1e-6 * q ** k < T:
        cuts.add(1e-6 * q ** k); cuts.add(-1e-6 * q ** k); k += 1
    cuts = sorted(cuts)
    ymax = arb(T)
    tot = arb(0)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if hi <= lo:
            continue
        Y = ball_hull(lo, hi)
        Wb = V_ball(Y, U) + acb(beta)
        Nu = N_upper(Wb, A, Cs)
        Wu = weight_upper(Y, U, beta, Cs, ymax)
        if Nu is None or Wu is None:
            return None
        tot += Nu * Wu
    return arb(tot.upper())


def tails(T, u0, K, bmax=1.0):
    Tb = arb(T); u = arb(u0)
    kappa = 1 - PI / (2 * Tb)                      # |W| >= |V| - 1 >= (2t/(pi u)) kappa for t >= T u
    eps = ((2 * Tb / PI) * kappa) ** (-arb(2) / 3)
    assert eps < arb('0.25')
    C1 = K + (arb(1) / 3 + K * eps) ** 2 / (1 - eps / 3 - K * eps * eps)
    tail1 = C1 * PI ** 2 / (2 * Tb) / kappa ** 2
    bm = arb(bmax)
    emax = bm * PI ** 2 * u / 4 + bm * bm * PI ** 2 / (4 * Tb * Tb)
    fac = (1 - emax) ** (-arb(4) / 3) / 3
    c0 = 2 * (PI / 2) ** (arb(2) / 3)
    part_a = bm * c0 * fac * (PI ** 2 / 4) * u ** (arb(2) / 3) * 3 * PI ** (arb(1) / 3)
    part_b = bm * bm * c0 * fac * (PI ** 2 / 4) * (arb(3) / 5) * Tb ** (-arb(5) / 3)
    return arb((tail1 + part_a + part_b).upper())


def alpha_box(r1, r2, th1, th2):
    R = ball_hull(r1, r2); Th = ball_hull(th1, th2)
    return acb(R * Th.cos(), R * Th.sin())


def delta_lower(A, Bt, u0, T, K, ny=3000, q=1.02):
    U = ball_hull(0.0, u0)
    I = inner_upper(A, Bt, U, T=T, ny=ny, q=q)
    if I is None:
        return None
    bmax = max(abs(float(Bt.lower())), abs(float(Bt.upper()))) * (1 + 1e-12)
    return 6 * arb(T) ** (arb(1) / 3) - I - tails(T, u0, K, bmax)


if __name__ == "__main__":
    import time
    from local import tail_constant
    K = tail_constant(rho1=0.25, n=4000)
    for (r1, r2, t1, t2, b1, b2) in [(1, 1, 0, 0, 0, 0), (1, 1, 0, 0.02, 0, 0.02), (0.5, 0.52, 0.5, 0.52, 1, 1), (1, 1, 0.5, 0.52, -0.5, -0.48)]:
        t0 = time.time()
        A = alpha_box(r1, r2, t1, t2); Bt = ball_hull(b1, b2)
        d = delta_lower(A, Bt, 1e-3, 50.0, K)
        print((r1, r2, t1, t2, b1, b2), "Delta >=", None if d is None else d.str(6), "%.1fs" % (time.time() - t0))
