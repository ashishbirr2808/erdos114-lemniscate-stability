"""Check that the certificate logs cover [R0, A0] without gaps and that every logged bound is below L*.
Optionally re-run a random sample of intervals from scratch (--recheck N)."""
import json, sys, random
from flint import arb

LSTAR = arb(2) ** (arb(1) / 3) * arb.pi().sqrt() * (arb(1) / 6).gamma() / (arb(2) / 3).gamma()
LSTAR_LO = 9.179724220
assert LSTAR.lower() > LSTAR_LO
A0 = (arb(3) * arb(3).sqrt() / 2) ** (arb(2) / 3)
R0 = 0.009          # the local certificate (local_cert.py) covers 0 < r <= 0.01

rows = []
for f in sys.argv[1:]:
    if f.endswith('.jsonl'):
        rows += [json.loads(l) for l in open(f) if l.strip()]
rows.sort(key=lambda d: d['r_lo'])
assert rows[0]['r_lo'] <= R0, "gap at the bottom"
cur = rows[0]['r_hi']
for d in rows[1:]:
    assert d['r_lo'] <= cur, f"gap between {cur} and {d['r_lo']}"
    cur = max(cur, d['r_hi'])
assert cur >= A0.upper(), f"top not covered: {cur} < A0"
assert all(d['upper'] < LSTAR_LO for d in rows)
print(f"coverage OK: {len(rows)} intervals cover [{rows[0]['r_lo']}, {cur}] ⊇ [{R0}, A0={A0.str(12)}]")
print(f"max certified upper bound {max(d['upper'] for d in rows):.7f} < {LSTAR_LO} < L* = {LSTAR.str(14)}")

if '--recheck' in sys.argv:
    from rig import upper
    n = int(sys.argv[sys.argv.index('--recheck') + 1])
    random.seed(0)
    for d in random.sample(rows, min(n, len(rows))):
        u = upper(d['r_lo'], d['r_hi'], nt=d['nt'], q=d['q'])
        assert u is not None and u < LSTAR_LO, d
    print(f"recheck OK on {n} random intervals")
