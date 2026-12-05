"""Local certificate: for every r in (0, 0.01] (u = r^{3/2} in (0, 1e-3]),
   L* - L(r) >= sqrt(r) * Delta_min > 0.
Delta(u) >= 2*(3 T^{1/3} - inner_upper_F) - tail1 - tail2   (see local.py docstring)."""
from flint import arb
from local import inner_upper_F, tail_constant
T = 50.0; u0 = 1e-3; rho1 = 0.25
# Branch check (Rouche on |h-1| = 0.8): |h^3-1| >= 0.8 (sqrt3 - 0.8)^2 > |eps h| <= rho1 * 1.8
lhs = arb('0.8') * (arb(3).sqrt() - arb('0.8')) ** 2; rhs = arb(rho1) * arb('1.8')
assert lhs > rhs, "branch isolation fails"
K = tail_constant(rho1=rho1, n=4000)
Tb = arb(T); u = arb(u0)
delta = 2 * u / 27 * arb('1.0001')                      # delta = 4u/(27(1+b)) <= 2u/27 * (1+1e-4) since b >= 1 - 1e-7
kappa = 1 - delta * arb.pi() / (2 * Tb)
Wmin = (2 * Tb / arb.pi()) * kappa                        # |W| >= 2t/(pi u) - delta >= Wmin on the outer region
eps = Wmin ** (-arb(2) / 3)
assert eps < rho1, "outer region not in tail-lemma range"
C1 = K + (arb(1) / 3 + K * eps) ** 2 / (1 - eps / 3 - K * eps * eps)
tail1 = C1 * arb.pi() ** 2 / (2 * Tb) / kappa ** 2
tail2 = 2 * delta * kappa ** (-arb(5) / 3) * (arb.pi() / 2) ** (arb(5) / 3) * Tb ** (-arb(2) / 3)
IF = inner_upper_F(T, u0, ny=8000)
inner = 2 * (3 * Tb ** (arb(1) / 3) - IF)
D = inner - tail1 - tail2
print("K =", K.str(6), " C1 =", C1.str(6), " eps =", eps.str(4))
print("inner >=", inner.str(8), " tail1 <=", tail1.str(6), " tail2 <=", tail2.str(6))
print("Delta_min >=", D.str(8), " =>  L* - L(r) >= %.4f * sqrt(r) for all r in (0, 0.01]" % float(D.lower()))
assert D > 0
