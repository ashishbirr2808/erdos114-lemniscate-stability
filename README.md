# Erdős Problem #114 in degree 3 (computer-assisted proof, draft)

**Claim.** For every monic cubic p, the lemniscate {|p(z)| = 1} has length at most
ℓ(z³ − 1) = 2^{1/3} √π Γ(1/6)/Γ(2/3) = 9.1797242223432…

Status: draft. **Not a new result**: n = 3 was proved by Dahlke (Zenodo, May 2026), and Teng Zhang (arXiv:2611.12830, Nov 2026) claims all n. This is an independent, differently structured computer-assisted verification.

## Structure of the proof
1. **Reduction** (Eremenko–Hayman 1999, Lemmas 4–5): some extremal cubic has both critical values on the unit
   circle. Up to symmetry this is p_r(z) = z³ + rz + √(1 − 4r³/27), 0 ≤ r ≤ A₀ = (3√3/2)^{2/3}; r = 0 is z³ + 1.
2. **Exact formula**: L(r) = (2/3) ∫₀^π N_r(t) dt / √(2|cos t − b_r|), N_r = Σ √|z_k² + 4r/3|.
3. **Local certificate** (`local_cert.py`): L* − L(r) ≥ 0.5842 √r for 0 < r ≤ 0.01 (blow-up at the cusp, u = r^{3/2} ∈ [0, 10⁻³] as one interval box).
4. **Global certificate** (`bnb.py` + `rig.py`): Arb interval bounds L(r) < 9.179724220 < L* on [0.009, A₀];
   logs `final_a.jsonl`, `final_b.jsonl` (837 intervals), checked by `verify_coverage.py`.

## Reproduce
```
pip install python-flint numpy scipy mpmath
python local_cert.py
python bnb.py 0.009 0.1 final_a.jsonl; python bnb.py 0.1 1.8898815748423128 final_b.jsonl
python verify_coverage.py final_a.jsonl final_b.jsonl --recheck 25
```
Exploratory numerics: `lem.py`, `lemacc.py`, `fam.py`, `famhp.py` (40-digit check), `model.py` (cusp model).

## New: sharp local stability (Theorem S)
For p = z³ + az + b with δ = max(|a|^{1/2}, ||b|−1|^{1/3}) ≤ 0.1:  L* − ℓ(p) ≥ 0.5 δ (exponent sharp; best constant 0.938307…).
```
python bnb3d.py A dir_A.jsonl; python bnb3d.py B dir_B.jsonl     # ~65 min on 2 cores
python verify_dirs.py dir_A.jsonl dir_B.jsonl
```
`modeln.py`: blow-up model deficit for general degree (numerics behind the all-degree conjecture).
