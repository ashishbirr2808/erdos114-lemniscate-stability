"""Rigorous lower bound for the rescaled deficit Delta(u) = (L* - L(r)) / s,  s = sqrt(r), u = s^3,
valid simultaneously for all u in [0, u0].

Rescaling z = s*zeta:  p_r(z) = u F(zeta) + b,  F = zeta^3 + zeta;  z^3 + 1 = u G(zeta) + 1, G = zeta^3.
With sigma_H(W) = sum_{H(zeta)=W} 1/|H'(zeta)| (coarea density) and t the angle on the unit circle:
    Delta(u) = (1/u) int_{-pi}^{pi} [ sigma_G(V(t)) - sigma_F(W(t)) ] dt,
    V = (e^{it}-1)/u,  W = V + delta,  delta = (1-b)/u = 4u / (27 (1+b)).
Inner part |t| <= T u  (y = t/u in [-T, T]):  V = i y E(u y),  E(x) = (e^{ix}-1)/(ix), |E-1| <= |x|/2, |E| <= 1.
    sigma_G(V) = |V|^{-2/3} >= |y|^{-2/3}                       => int_0^T sigma_G >= 3 T^{1/3}.
    sigma_F(W) = sum sqrt|zeta_k^2 + 4/3| / (3 sqrt(|W - v+||W - v-|)),  v+- = +-2i/(3 sqrt3),
    |W - v+||W - v-| = 2|cos(uy) - b| / u^2 = |A - y^2 S^2|,  A = 8/(27(1+b)),  S = sin(uy/2)/(uy/2).
Outer part: tail lemma (see tail_constant) gives |sigma_F(W) - |W|^{-2/3}| <= C1 |W|^{-2} for |W| >= X0,
and | |V|^{-2/3} - |W|^{-2/3} | <= (2/3) delta min(|V|,|W|)^{-5/3}.
"""
import numpy as np
from flint import arb, acb, ctx
from rig import ball_hull

ctx.prec = 80
SQ3 = arb(3).sqrt()
C_PLUS = acb(0, 1 / SQ3)                 # critical point i/sqrt3
V_PLUS = acb(0, 2 / (3 * SQ3))           # critical value 2i/(3 sqrt3)


def disc_ball(c, rad):
    return acb(arb(c.real.mid(), (c.real.rad() + rad).upper()),
               arb(c.imag.mid(), (c.imag.rad() + rad).upper()))


def W_ball(Y, U):
    """Enclosure of W(y,u) for y in Y, u in U (U subset [0, u0])."""
    x = arb((Y * U).upper())                      # |u y| max (y, u >= 0)
    E = acb(arb(1, (x / 2).upper()), arb(0, (x / 2).upper()))
    b = (1 - 4 * U * U / 27).sqrt()
    delta = 4 * U / (27 * (1 + b))
    return acb(0, 1) * acb(Y) * E + acb(delta)


def N_upper_F(Wb):
    """Upper bound of sum_k sqrt|zeta_k^2 + 4/3| over roots of zeta^3 + zeta = W, W in ball Wb."""
    best = None
    # (a) cluster around c = i/sqrt3 (Rouche):  F(z) - v+ = (z-c)^2 (z+2c)
    M = abs(Wb - V_PLUS).upper()
    cm = abs(C_PLUS).lower()
    rho0 = (arb(M) / (3 * cm)).sqrt(); rho = None
    for fac in (1.02, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0):
        cand = arb((rho0 * fac).upper())
        if cand * cand * (3 * cm - cand) > M and cand < cm:
            rho = cand; break
    if rho is not None:
        f = lambda z: arb(abs(z * z + acb(4) / 3).upper()).sqrt()
        best = arb((2 * f(disc_ball(C_PLUS, rho)) + f(disc_ball(-2 * C_PLUS, 2 * rho))).upper())
    # (b) Weierstrass inclusion discs around numerical roots
    w0 = complex(float(Wb.real.mid()), float(Wb.imag.mid()))
    zs = np.roots([1, 0, 1, -w0])
    Z = [acb(float(z.real), float(z.imag)) for z in zs]
    discs = []
    ok = True
    for k in range(3):
        P = Z[k] ** 3 + Z[k] - Wb
        den = arb(1)
        for j in range(3):
            if j != k:
                den *= abs(Z[k] - Z[j])
        if not (den > 0):
            ok = False; break
        discs.append([Z[k], arb((3 * abs(P) / den).upper()), 1])
    if ok:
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
            tot += m * arb(abs(disc_ball(c, rad) ** 2 + acb(4) / 3).upper()).sqrt()
        tot = arb(tot.upper())
        if best is None or tot < best:
            best = tot
    return best


def weight_upper_y(Y, U):
    """Upper bound of int_Y dy / (3 sqrt|A - y^2 S^2|) for all u in U.

    With f(y) = y S(uy/2) (increasing, f' >= 1 - (uy)^2/4), f(y_c)^2 = A:
    |A - f(y)^2| = |f(y)-f(y_c)| (f(y)+f(y_c)) >= (1-eta) |y - y_c| (y + y_c) Smin, so
    |A - y^2 S^2| >= K |y^2 - y_c^2|, K = (1-eta) Smin, and int dy/sqrt|y^2 - Yc^2| is in closed form."""
    ylo, yhi = arb(Y.lower()), arb(Y.upper())
    umax = arb(U.upper())
    xm = umax * max(yhi, arb(1))                 # covers y and y_c (< 1)
    Smin = 1 - xm * xm / 24
    eta = xm * xm / 4
    K = arb(((1 - eta) * Smin).lower())
    b = (1 - 4 * U * U / 27).sqrt()
    A = 8 / (27 * (1 + b))
    # y_c in [sqrt(A_lo), sqrt(A_hi)/Smin]
    yc_lo = arb(A.lower()).sqrt().lower(); yc_hi = (arb(A.upper()).sqrt() / Smin).upper()
    yc_lo = arb(yc_lo); yc_hi = arb(yc_hi)
    if yc_hi <= ylo:      # singularity below Y: acosh(yhi/yc) - acosh(ylo/yc), increasing in yc
        J = (yhi / yc_hi).acosh() - (ylo / yc_hi).acosh()
    elif yc_lo >= yhi:    # above: asin(yhi/yc) - asin(ylo/yc), decreasing in yc
        J = (yhi / yc_lo).asin() - (ylo / yc_lo).asin()
    else:                 # inside: int = [pi/2 - asin(ylo/yc)] + acosh(yhi/yc); first term increasing in yc,
                          # second decreasing in yc, so bound each at its own worst endpoint
        a1 = arb.pi() / 2 - ((ylo / yc_hi).asin() if ylo < yc_hi else arb.pi() / 2)
        a2 = (yhi / yc_lo).acosh() if yhi > yc_lo else arb(0)
        J = a1 + a2
    direct = None
    d = A - acb(Y).real ** 2           # crude: |A - y^2 S^2| >= |A - y^2| - y^2 (1 - S^2)
    gap = abs(arb(A.mid(), A.rad()) - Y * Y).lower() - (yhi * yhi * (1 - Smin * Smin)).upper()
    if gap > 0:
        direct = arb(((yhi - ylo) / (3 * arb(gap).sqrt())).upper())
    res = arb((J / (3 * K.sqrt())).upper())
    if direct is not None and direct < res:
        res = direct
    return res


def inner_upper_F(T, u0, ny=4000, q=1.01):
    """Upper bound of int_0^T sigma_F(W(y,u)) dy valid for all u in [0, u0]."""
    U = ball_hull(0.0, u0)
    yc = float((8 / 27 / 2) ** 0.5)          # ~ 0.3849
    cuts = set(np.linspace(0, T, ny + 1).tolist())
    w = 1e-9; k = 0
    while w * q ** k < T:
        for c in (yc - w * q ** k, yc + w * q ** k):
            if 0 < c < T:
                cuts.add(c)
        k += 1
    # keep a small protected window around y_c
    win = (yc - 2e-6, yc + 2e-6)
    cuts = sorted([c for c in cuts if not (win[0] < c < win[1])] + list(win))
    tot = arb(0)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        Y = ball_hull(lo, hi)
        Nu = N_upper_F(W_ball(Y, U))
        Wu = weight_upper_y(Y, U)
        if Nu is None or Wu is None:
            return None
        tot += Nu * Wu
    return arb(tot.upper())


def tail_constant(rho1=0.5, n=2000):
    """K with |phi(eps) - 1 - eps/3| <= K |eps|^2 for |eps| <= rho1, where phi = 3/(3h^2 + eps),
    h the branch of h^3 + eps h = 1 with h(0) = 1. Max principle: K = max_{|eps|=rho1} |phi-1-eps/3| / rho1^2,
    evaluated on n arcs; on each arc h is enclosed by a disc around the numerical root, certified by
    the Weierstrass inclusion and separation from the other two roots."""
    mx = arb(0)
    for j in range(n):
        th = ball_hull(2 * np.pi * j / n, 2 * np.pi * (j + 1) / n)
        eps = rho1 * acb(th.cos(), th.sin())
        e0 = complex(float(eps.real.mid()), float(eps.imag.mid()))
        hs = np.roots([1, 0, e0, -1])
        k = int(np.argmin(abs(hs - 1)))
        H = [acb(float(h.real), float(h.imag)) for h in hs]
        P = H[k] ** 3 + eps * H[k] - 1
        den = abs(H[k] - H[(k + 1) % 3]) * abs(H[k] - H[(k + 2) % 3])
        rad = arb((3 * abs(P) / den).upper())
        # separation: other discs must be disjoint (radius bound by the same formula)
        hb = disc_ball(H[k], rad)
        if not (abs(H[k] - 1).upper() + rad < 0.8):
            return None
        phi = 3 / (3 * hb * hb + eps)
        val = abs(phi - 1 - eps / 3)
        if val.upper() > mx:
            mx = arb(val.upper())
    return arb((mx / (rho1 * rho1)).upper())


if __name__ == "__main__":
    import time, sys
    T = float(sys.argv[1]) if len(sys.argv) > 1 else 50.0
    u0 = float(sys.argv[2]) if len(sys.argv) > 2 else 3.2e-5
    ny = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
    t0 = time.time()
    K = tail_constant()
    print("tail K =", K, "%.1fs" % (time.time() - t0))
    t0 = time.time()
    IF = inner_upper_F(T, u0, ny=ny)
    G = 3 * arb(T) ** (arb(1) / 3)
    print("int_0^T sigma_G >=", G, "  int_0^T sigma_F <=", IF, "%.1fs" % (time.time() - t0))
    print("inner deficit lower bound (two halves):", 2 * (G - IF))
