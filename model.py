import numpy as np
from scipy.integrate import quad
def summ(y,al,be):
    z=np.roots([1,0,al,-(be+1j*y)])
    return np.sum(1/np.abs(3*z*z+al))
def Dmodel(al,be):
    f=lambda y: abs(y)**(-2/3)-summ(y,al,be)
    # singular points: y where be+iy is a critical value, and y=0
    c=np.sqrt(-al/3+0j); cvs=[(c**3+al*c), -(c**3+al*c)]
    pts=sorted(set([0.0]+[float(v.imag) for v in cvs]))
    edges=[-np.inf]+pts+[np.inf]
    tot=0
    for lo,hi in zip(edges[:-1],edges[1:]):
        tot+=quad(f,lo,hi,limit=400,epsabs=1e-10,epsrel=1e-10)[0]
    return tot
def admissible(al,be):
    c=np.sqrt(-al/3+0j); om=(2*al/3)*c
    return abs(om.real)<=be+1e-15
if __name__=="__main__":
    print("D(0,1)=",Dmodel(0,1),"expect 4.4810052")
    rows=[]
    for be in np.linspace(0,1,21):
        for r in np.linspace(0,1,21):
            for ph in np.linspace(0,np.pi/3,13):
                al=r*np.exp(1j*ph)
                if max(r**1.5,be)<0.999: continue   # normalisation max(|al|^1.5,be)=1
                if not admissible(al,be): continue
                rows.append((Dmodel(al,be),be,r,ph))
    rows.sort()
    print(len(rows),"admissible normalised directions; smallest deficits:")
    for x in rows[:10]: print("  D=%.5f beta=%.3f |alpha|=%.3f arg=%.3f"%x)
    print("largest:",rows[-1])
