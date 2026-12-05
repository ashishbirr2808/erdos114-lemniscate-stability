"""Check that the certified direction boxes tile both faces (boxes come from bisecting an initial grid,
so they are non-overlapping; equal total area then means full coverage) and that every bound exceeds the target."""
import json, sys, numpy as np
CT = 0.5
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f) if l.strip()]
area = {'B': 0.0, 'A+': 0.0, 'A-': 0.0}
for d in rows:
    k, x1, x2, y1, y2 = d['box']
    assert d['delta_lower'] > CT
    area[k] += (x2 - x1) * (y2 - y1)
target = {'B': (np.pi / 3) * 2.0, 'A+': 1.0 * np.pi / 3, 'A-': 1.0 * np.pi / 3}
for k in area:
    print(k, "area %.12f target %.12f" % (area[k], target[k]))
    assert abs(area[k] - target[k]) < 1e-9
# pairwise overlap check (interiors)
bx = [d['box'] for d in rows]
for k in area:
    B = [b for b in bx if b[0] == k]
    for i in range(len(B)):
        for j in range(i + 1, len(B)):
            a, b = B[i], B[j]
            ox = min(a[2], b[2]) - max(a[1], b[1]); oy = min(a[4], b[4]) - max(a[3], b[3])
            assert not (ox > 1e-12 and oy > 1e-12), (a, b)
print(f"OK: {len(rows)} boxes tile all faces; min certified Delta = {min(d['delta_lower'] for d in rows):.4f} > {CT}")
