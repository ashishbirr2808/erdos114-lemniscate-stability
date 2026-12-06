# How fast does a lemniscate shrink? Sharp stability for the Erdős-Herzog-Piranian problem

Code, certificates and paper for: **Ashish Ranjan**, *How fast does a lemniscate shrink? Sharp stability for the Erdős-Herzog-Piranian problem* (preprint, 2026). The paper is in [`paper/`](paper/).

The Erdős-Herzog-Piranian conjecture (Erdős problem #114) says that among monic polynomials of degree n the lemniscate {|p| = 1} is longest for z^n - 1. It was proved for n = 3 by Dahlke, for large n by Tao, and announced for all n by Zhang. This repository studies how fast the length decreases away from z^n - 1.

## Results

| Result | Status | Files |
|---|---|---|
| Theorem 1: for p = z³ + az + b with δ = max(\|a\|^{1/2}, \|\|b\|-1\|^{1/3}) ≤ 0.1, ℓ(z³-1) - ℓ(p) ≥ 0.5 δ | rigorous (interval arithmetic) | `local3d.py`, `bnb3d.py`, `dir_A.jsonl`, `dir_B.jsonl`, `verify_dirs.py` |
| Independent proof of the degree-3 conjecture | rigorous (interval arithmetic) | `rig.py`, `local.py`, `local_cert.py`, `bnb.py`, `final_a.jsonl`, `final_b.jsonl`, `verify_coverage.py` |
| Theorem 3: exact radial decay constant 2n - 2^{1-1/n} ∫₀¹ u^{-1/(2n)}(1+u)^{1/n-1} du | proved (closed form) | paper, Section 5 |
| Proposition 4: slowest directions have critical values on the circle | proof sketch | paper, Section 6 |
| Conjecture 5: one petal detaches | numerical evidence, n = 3 to 7 | `modeln.py`, `model.py` |

Numerically the best constant in Theorem 1 is 0.938307..., attained when both critical values lie on the unit circle.

## Reproduce

```
pip install python-flint numpy scipy mpmath

# degree-3 inequality
python local_cert.py
python bnb.py 0.009 0.1 final_a.jsonl
python bnb.py 0.1 1.8898815748423128 final_b.jsonl
python verify_coverage.py final_a.jsonl final_b.jsonl --recheck 25

# Theorem 1 (about 65 minutes on 2 cores)
python bnb3d.py A dir_A.jsonl
python bnb3d.py B dir_B.jsonl
python verify_dirs.py dir_A.jsonl dir_B.jsonl
```

The certified parts use Arb ball arithmetic (python-flint, 80 bits). Exploratory numerics: `lem.py`, `lemacc.py`, `fam.py`, `famhp.py` (40 digits).

## Status

Preprint, not peer reviewed. Computations and drafting were assisted by an AI system (Claude, Anthropic); the author takes responsibility for the content.
