"""Rigorous upper bound for the lemniscate length along the reduced cubic family.

p_r(z) = z^3 + r z + b_r,  b_r = sqrt(1 - 4 r^3/27),  0 <= r <= A0 = (3 sqrt3 / 2)^(2/3).
Both critical values of p_r equal e^{+-i psi}, cos psi = b_r (Eremenko-Hayman Lemma 5 reduction).

Exact identity (c = +-i sqrt(r/3) the critical points, p(z) - p(c) = (z-c)^2 (z+2c)):
    1/|p'(z)| = sqrt|z^2 + 4r/3| / (3 sqrt(|w - v+| |w - v-|)),   |w-v+||w-v-| = 2|cos t - b|,
so   L(r) = 2 * int_0^pi  N_r(t) / (3 sqrt(2 |cos t - b_r|)) dt,   N_r(t) = sum_k sqrt|z_k^2 + 4r/3|.

upper(r_lo, r_hi, tcuts) returns an Arb upper bound valid for every r in [r_lo, r_hi].
All quantities feeding the bound are computed with Arb balls (python-flint), so rounding is
accounted for; approximate roots come from numpy but are only used as centres of inclusion discs
whose radii are certified with Arb.
"""
import numpy as np
from flint import arb, acb, ctx

ctx.prec = 80
PI = arb.pi()


def iv(lo, hi):
    """Arb ball containing [lo, hi] (lo, hi are floats or arbs)."""
    lo, hi = arb(lo), arb(hi)
    mid = (lo + hi) / 2
    rad = (hi - lo) / 2
    return arb(mid.mid(), (rad.upper() + mid.rad()))  # mid() exact, add slack


def ball_hull(lo, hi):
    lo = arb(lo); hi = arb(hi)
    a = lo.lower(); b = hi.upper()
    return arb((a + b) / 2, (b - a) / 2 + arb(2) ** -70)


def root_discs(R, B, T):
    """Inclusion discs for roots of z^3 + R z + (B - e^{iT}) valid for all r in R, b in B, t in T.

    Returns list of (centre acb, radius arb, multiplicity) after merging overlapping discs.
    Uses the Weierstrass/Durand-Kerner inclusion theorem (Braess-Hadeler):
    discs |z - zk| <= n |P(zk)| / prod_{j!=k} |zk - zj|; every connected component of the union
    made of m discs contains exactly m roots.
    """
    r0 = float(R.mid()); b0 = float(B.mid()); t0 = float(T.mid())
    zs = np.roots([1, 0, r0, b0 - np.exp(1j * t0)])
    W = acb(T.cos(), T.sin())
    Z = [acb(float(z.real), float(z.imag)) for z in zs]
    discs = []
    for k in range(3):
        zk = Z[k]
        P = zk ** 3 + acb(R) * zk + (acb(B) - W)
        den = arb(1)
        for j in range(3):
            if j != k:
                den = den * abs(zk - Z[j])
        if not (den > 0):
            return None
        rad = (3 * abs(P) / den).upper()
        discs.append([zk, arb(rad), 1])
    # merge overlapping discs into enclosing discs
    merged = True
    while merged and len(discs) > 1:
        merged = False
        for i in range(len(discs)):
            for j in range(i + 1, len(discs)):
                ci, ri, mi = discs[i]; cj, rj, mj = discs[j]
                d = abs(ci - cj)
                if not (d > ri + rj):
                    c = (ci + cj) / 2
                    rr = (abs(ci - c) + ri).upper()
                    rr2 = (abs(cj - c) + rj).upper()
                    discs[i] = [c, arb(max(float(rr), float(rr2)) * (1 + 1e-12) + 1e-300), mi + mj]
                    del discs[j]
                    merged = True
                    break
            if merged:
                break
    return discs


def disc_ball(c, rad):
    return acb(arb(c.real.mid(), (c.real.rad() + rad).upper()),
               arb(c.imag.mid(), (c.imag.rad() + rad).upper()))


def N_cluster(R, B, T):
    """Bound via the critical point c = i sqrt(r/3) with value v = e^{i psi}:
    p(z) - v = (z-c)^2 (z+2c).  If rho^2 (3|c| - rho) > sup|w - v|, Rouche gives exactly two roots
    in |z - c| < rho; the third root is -(z1+z2), inside |z + 2c| <= 2 rho."""
    c = acb(0, (R / 3).sqrt())
    v = B + acb(0, 1) * (2 * R / 3) * (R / 3).sqrt()
    W = acb(T.cos(), T.sin())
    M = abs(W - v).upper()
    cm = abs(c).lower()
    if not (cm > 0):
        return None
    rho0 = (arb(M) / (3 * cm)).sqrt()
    rho = None
    for fac in (1.02, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0):
        cand = arb((rho0 * fac).upper())
        if cand * cand * (3 * cm - cand) > M and cand < cm:
            rho = cand; break
    if rho is None:
        return None
    z12 = disc_ball(c, rho)
    z3 = disc_ball(-2 * c, 2 * rho)
    f = lambda z: arb(abs(z * z + 4 * acb(R) / 3).upper()).sqrt()
    return arb((2 * f(z12) + f(z3)).upper())


def N_upper(R, B, T):
    nc = N_cluster(R, B, T)
    discs = root_discs(R, B, T)
    if discs is None:
        if nc is not None:
            return nc
        W = acb(T.cos(), T.sin())
        Rc = 1 + abs(acb(R)) + abs(acb(B) - W)      # Cauchy root bound
        return arb((3 * (Rc * Rc + 4 * R / 3).sqrt()).upper())
    tot = arb(0)
    for c, rad, m in discs:
        zb = acb(arb(c.real.mid(), (c.real.rad() + rad).upper()),
                 arb(c.imag.mid(), (c.imag.rad() + rad).upper()))
        val = abs(zb * zb + 4 * acb(R) / 3)
        tot += m * arb(val.upper()).sqrt()
    tot = arb(tot.upper())
    if nc is not None and nc < tot:
        return nc
    return tot


def weight_upper(T, B, PSI):
    """Upper bound of int_T dt / sqrt(2 |cos t - b|), valid for all b = cos psi, psi in PSI (T within [0, pi]).

    |cos t - cos psi| = 2 sin(x1) sin(x2), x1 = |t-psi|/2, x2 = (t+psi)/2 in [0, pi], and
    sin x >= x (1 - x^2/6) for x in [0, pi/2]; sin x2 >= (pi - x2)(1-(pi-x2)^2/6) otherwise, so
    2|cos t - cos psi| >= |t^2 - psi^2| * F with F = f(x1max) f(x2) explicit, and
    int dt / sqrt|t^2 - psi^2| has closed forms (arcsin below psi, arccosh above)."""
    tlo, thi = arb(T.lower()), arb(T.upper())
    x1max = (arb(max(T.upper(), PSI.upper()) - min(T.lower(), PSI.lower())) / 2).upper()
    x1max = arb(x1max)
    if x1max > arb.pi() / 2:
        return None
    f1 = 1 - x1max * x1max / 6
    X2 = (T + PSI) / 2
    # lower bound of sin(x2)/x2-type factor: use sin x2 >= x2 f(x2) when x2 <= pi/2;
    # we need 2 sin x1 sin x2 >= (t-psi)(t+psi)/2 * F  ->  F = f1 * sin(x2)/x2
    x2lo = X2.lower()
    if not (x2lo > 0):
        # x2 can be 0 only if t = psi = 0; then use the factor sin x2 / x2 >= f(x2max)
        g = 1 - arb(X2.upper()) ** 2 / 6
    else:
        g = (X2.sin() / X2).lower()
        g = arb(g)
    F = f1 * g
    if not (F > 0):
        return None
    plo, phi = arb(PSI.lower()), arb(PSI.upper())
    if phi <= tlo:                       # psi below T: int acosh, worst psi = largest
        if not (phi > 0):
            # psi could be 0: integrand 1/t, use psi-ball directly (lo>0 needed)
            if not (tlo > 0):
                return None
            J = (thi / tlo).log()
        else:
            # acosh(thi/psi) - acosh(tlo/psi) is increasing in psi (derivative = [l/sqrt(l^2-psi^2) - h/sqrt(h^2-psi^2)]/psi > 0)
            J = (thi / phi).acosh() - ((tlo / phi).acosh() if tlo > phi else arb(0))
            J = arb(J.upper())
    elif plo >= thi:                     # psi above T: arcsin, increasing in psi? evaluate both ends + ball
        # asin(thi/psi) - asin(tlo/psi) is decreasing in psi: worst case psi = plo
        J = (thi / plo).asin() - (tlo / plo).asin()
        J = arb(J.upper())
    else:                                # psi inside T
        if not (plo > 0):
            return None
        lo_ = plo if plo > tlo else tlo
        hi_ = phi if phi < thi else thi
        Pin = arb((lo_ + hi_) / 2, (hi_ - lo_) / 2)        # ball built from Arb endpoints (no float rounding)
        J = (arb.pi() / 2 - (tlo / Pin).asin()) + ((thi / Pin).acosh() if thi > Pin else (thi / Pin.lower()).acosh())
        J = arb(J.upper())
        # brute safety: also bound by sampling psi endpoints
        for p in (plo, phi):
            if p > tlo and p < thi:
                Jp = (arb.pi() / 2 - (tlo / p).asin()) + (thi / p).acosh()
                if Jp > J:
                    J = arb(Jp.upper())
    if J != J or not J.is_finite():
        return None
    res = arb((J / F.sqrt()).upper())
    d = T.cos() - B
    if d > 0 or d < 0:
        direct = arb(((thi - tlo) / (2 * abs(d).lower()).sqrt()).upper())
        if direct < res:
            res = direct
    return res


def upper(r_lo, r_hi, nt=400, refine_sing=True, q=1.03):
    A0 = (arb(3) * arb(3).sqrt() / 2) ** (arb(2) / 3)
    R = ball_hull(r_lo, r_hi)
    B2 = (1 - 4 * R ** 3 / 27)
    if B2.lower() > 0:
        B = B2.sqrt()
    else:
        # b = sqrt(max(0, 1 - 4r^3/27)) lies in [0, sqrt(B2.upper)]
        bu = float(arb(max(float(B2.upper()), 0.0)).sqrt().upper()) * (1 + 1e-15) + 1e-300
        B = ball_hull(0.0, bu)
    PSI = B.acos()
    psi_lo = float(PSI.lower()); psi_hi = float(PSI.upper())
    # t grid: uniform, plus geometric refinement around [psi_lo, psi_hi]
    cuts = set(np.linspace(0, np.pi, nt + 1).tolist())
    if refine_sing:
        w = max(psi_hi - psi_lo, 1e-12)
        k = 0
        while w * q ** k < np.pi:
            for c in (psi_lo - w * q ** k, psi_hi + w * q ** k):
                if 0 < c < np.pi:
                    cuts.add(c)
            k += 1
        cuts.add(psi_lo); cuts.add(psi_hi)
    pad = min(4 * (psi_hi - psi_lo), 0.002) + 1e-9
    U = (max(0.0, psi_lo - pad), min(np.pi, psi_hi + pad))
    cuts = sorted([c for c in cuts if not (U[0] < c < U[1])] + [U[0], U[1]])
    tot = arb(0)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if hi <= lo:
            continue
        T = ball_hull(lo, hi)
        Nu = N_upper(R, B, T)
        Wu = weight_upper(T, B, PSI)
        if Nu is None or Wu is None:
            return None
        tot += Nu * Wu
    return arb((2 * tot / 3).upper())


if __name__ == "__main__":
    import time
    LS = 9.179724221913635
    for (a, b) in [(1.0, 1.001), (0.1, 0.1001), (1.8, 1.8899)]:
        t = time.time(); u = upper(a, b, nt=800)
        print(a, b, "upper", u, "margin", LS - float(u), "%.1fs" % (time.time() - t))
