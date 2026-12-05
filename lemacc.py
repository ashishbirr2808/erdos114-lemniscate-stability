import numpy as np
from scipy.integrate import quad
def _f(t,a,b):
    z=np.roots([1,0,a,b-np.exp(1j*t)])
    return np.sum(1/np.abs(3*z*z+a))
def critvals(a,b):
    c=np.sqrt(-a/3+0j)
    return np.array([c**3+a*c+b, -c**3-a*c+b])
def Lacc(a,b,eps=1e-10):
    cv=critvals(a,b)
    pts=sorted(set([float(np.angle(v)%(2*np.pi)) for v in cv]))
    # integrate over [0,2pi] split at critical-value angles (singular / peaked points)
    edges=[0.0]+[p for p in pts if 1e-12<p<2*np.pi-1e-12]+[2*np.pi]
    tot=0
    for lo,hi in zip(edges[:-1],edges[1:]):
        v,_=quad(_f,lo,hi,args=(a,b),limit=500,epsabs=eps,epsrel=eps)
        tot+=v
    return tot
if __name__=="__main__":
    print(Lacc(0,1), "target 9.179724221913635")
    print(Lacc(0,0.5), Lacc(0.3,1-1e-3))
