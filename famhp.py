from mpmath import mp, mpf, polyroots, sqrt, sin, asin, exp, pi, quad, fabs, mpc
mp.dps=40
LS=mpf('9.17972422191363539388775607902')
def Lhp(r):
    r=mpf(r); om=4*r**3/27; b=sqrt(1-om); omb=om/(1+b)
    psi=2*asin(sqrt(omb/2))
    def f(t):
        zs=polyroots([1,0,r,b-exp(1j*t)],maxsteps=200,extraprec=200)
        d=fabs(omb-2*sin(t/2)**2)
        return sum(sqrt(fabs(z*z+4*r/3)) for z in zs)/(3*sqrt(2*d))
    pts=[0,psi,2*psi,8*psi,64*psi,pi/8,pi]
    pts=sorted(set([p for p in pts if p<=pi]))
    return 2*quad(f,pts,maxdegree=10)
if __name__=="__main__":
    import sys
    for r in sys.argv[1:]:
        L=Lhp(r); print(r, "L*-L =", mp.nstr(LS-L,12), " /sqrt r =", mp.nstr((LS-L)/sqrt(mpf(r)),12))
