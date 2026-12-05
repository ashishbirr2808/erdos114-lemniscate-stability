import numpy as np, warnings
from scipy.integrate import quad
from lemacc import Lacc
warnings.filterwarnings("ignore")
A0=(3*np.sqrt(3)/2)**(2/3)
LS=9.179724221913635
def N(t,r,b):
    z=np.roots([1,0,r,b-np.exp(1j*t)])
    return np.sum(np.sqrt(np.abs(z*z+4*r/3)))
def Lfam(r,eps=1e-11):
    b=np.sqrt(max(0.0,1-4*r**3/27)); psi=np.arccos(b)
    f=lambda t: N(t,r,b)/(3*np.sqrt(2*abs(np.cos(t)-b)))
    pts=[0,psi,np.pi] if 0<psi<np.pi else [0,np.pi]
    s=sum(quad(f,lo,hi,limit=400,epsabs=eps,epsrel=eps)[0] for lo,hi in zip(pts[:-1],pts[1:]) if hi>lo)
    return 2*s
if __name__=="__main__":
    print("A0",A0)
    for r in [0.0,1e-4,1e-3,0.01,0.1,0.5,1.0,1.5,A0]:
        b=np.sqrt(max(0,1-4*r**3/27))
        L=Lfam(r); print(f"r={r:.4g} L={L:.10f}  check={Lacc(r,b):.10f}  deficit={LS-L:.5e}  /sqrt(r)={(LS-L)/np.sqrt(r) if r>0 else 0:.4f}")
