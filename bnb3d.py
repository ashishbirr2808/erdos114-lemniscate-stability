"""Branch and bound: Delta(u; alpha, beta) >= CTARGET for all u in [0, U0] and every direction.
Face B: |alpha| = 1, arg alpha in [0, pi/3], beta in [-1, 1].
Face A: beta = +-1, |alpha| in [0, 1], arg alpha in [0, pi/3].
Box format (kind, x1, x2, y1, y2): kind 'B' -> (theta, beta); 'A+'/'A-' -> (r, theta)."""
import sys, json, time, numpy as np
from local3d import delta_lower, alpha_box
from local import tail_constant
from rig import ball_hull
CT = 0.5; U0 = 1e-3; T = 50.0
face = sys.argv[1]; out = open(sys.argv[2], 'w')
K = tail_constant(rho1=0.25, n=4000)
def evalbox(b):
    kind, x1, x2, y1, y2 = b
    if kind == 'B':
        A = alpha_box(1.0, 1.0, x1, x2); Bt = ball_hull(y1, y2)
    else:
        A = alpha_box(x1, x2, y1, y2); s = 1.0 if kind == 'A+' else -1.0; Bt = ball_hull(s, s)
    for ny, q in [(4000, 1.02), (10000, 1.01), (40000, 1.005)]:
        d = delta_lower(A, Bt, U0, T, K, ny=ny, q=q)
        if d is not None and d > CT:
            return d, ny
        if d is not None and float(d.upper()) < CT - 0.5:
            break      # far off: split rather than refine the grid
    return d, None
stack = []
if face == 'B':
    for th in np.linspace(0, np.pi / 3, 11)[:-1]:
        for be in np.linspace(-1, 1, 11)[:-1]:
            stack.append(('B', th, th + np.pi / 30, be, be + 0.2))
else:
    for kind in ('A+', 'A-'):
        for r in np.linspace(0, 1, 6)[:-1]:
            for th in np.linspace(0, np.pi / 3, 4)[:-1]:
                stack.append((kind, r, r + 0.2, th, th + np.pi / 9))
done = 0; worst = 1e9; t0 = time.time()
while stack:
    b = stack.pop()
    d, ny = evalbox(b)
    if ny is not None:
        worst = min(worst, float(d.lower())); done += 1
        out.write(json.dumps({"box": b, "delta_lower": float(d.lower()), "ny": ny}) + "\n"); out.flush()
        if done % 20 == 0:
            print(f"{done} boxes, worst {worst:.4f}, stack {len(stack)}, {time.time()-t0:.0f}s", flush=True)
    else:
        kind, x1, x2, y1, y2 = b
        if max(x2 - x1, y2 - y1) < 1e-4:
            print("FAILED", b, d, flush=True); sys.exit(1)
        if (x2 - x1) >= (y2 - y1):
            m = (x1 + x2) / 2; stack += [(kind, x1, m, y1, y2), (kind, m, x2, y1, y2)]
        else:
            m = (y1 + y2) / 2; stack += [(kind, x1, x2, y1, m), (kind, x1, x2, m, y2)]
print(f"ALL CERTIFIED face {face}: {done} boxes, Delta >= {worst:.4f} > {CT}, {time.time()-t0:.0f}s", flush=True)
