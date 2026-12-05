import sys, time, json
from flint import arb
from rig import upper
# L* lower bound: certified separately (polar formula); use 9.1797242219 - 1e-9 conservatively here
LSTAR_LO = 9.179724220
A0 = float(((arb(3) * arb(3).sqrt() / 2) ** (arb(2) / 3)).upper()) * (1 + 1e-15)
r0 = float(sys.argv[1]); RHI = float(sys.argv[2]) if len(sys.argv) > 2 else A0; LOGF = sys.argv[3] if len(sys.argv) > 3 else 'bnb_log.jsonl'
log = open(LOGF, 'w')
stack = []
# initial geometric partition, relative width 2%
r = r0
while r < RHI:
    nr = min(r * 1.02, RHI); stack.append((r, nr)); r = nr
stack.reverse()
done = 0; t0 = time.time(); worst = 1e9
while stack:
    lo, hi = stack.pop()
    ok = False
    for nt, q in [(2000, 1.01), (8000, 1.001)]:
        u = upper(lo, hi, nt=nt, q=q)
        if u is not None and u < LSTAR_LO:
            ok = True; break
    if ok:
        m = LSTAR_LO - float(u.upper()); worst = min(worst, m)
        log.write(json.dumps({"r_lo": lo, "r_hi": hi, "upper": float(u.upper()), "nt": nt, "q": q}) + "\n")
        done += 1
        if done % 50 == 0:
            log.flush(); print(f"{done} intervals certified, at r={lo:.4g}, worst margin {worst:.5f}, {time.time()-t0:.0f}s", flush=True)
    else:
        mid = (lo * hi) ** 0.5
        if hi - lo < 1e-9:
            print("FAILED at", lo, hi, u, flush=True); sys.exit(1)
        stack.append((mid, hi)); stack.append((lo, mid))
log.close()
print(f"ALL CERTIFIED: r in [{r0}, {A0}] with {done} intervals, worst margin {worst:.6f}, {time.time()-t0:.0f}s")
