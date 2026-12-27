"""Practicality: how many dual-ascent iterations are needed? Smoothing bias vs tau. Hellmann-Feynman forces."""
import numpy as np, time
from spmodel import *
from lnr import *
from scipy.optimize import minimize
t0=time.time()
def prob(phi,kind):
    sym,pos,bonds=butadiene(phi); H,nb,norb,Ne=build(sym,pos,bonds); orbs=atom_orbs(norb)
    cl,_=clusters_from_atoms({'star':star_sets,'bondstar':bondstar_sets}[kind](nb),orbs)
    return LNR(H,cl,Ne),exact_band(H,Ne),H
def fixed_iter(L,tau,nit,z0=None):
    nx=L.off[-1]; z=np.zeros(nx+1) if z0 is None else z0.copy()
    if z0 is None: z[nx]=np.median(np.linalg.eigvalsh(L.H))
    def f(z):
        v,g,gm,_,_=L.dual(z[:nx],z[nx],tau); return -v,-np.concatenate([g,[gm]])
    r=minimize(f,z,jac=True,method='L-BFGS-B',options=dict(maxiter=nit,maxfun=3*nit,ftol=0,gtol=0,maxcor=20))
    return -r.fun,L.dual(r.x[:nx],r.x[nx],0.0,grad=False),r.x,r.nfev
print("# butadiene sp, torsion barrier E(90)-E(180) [exact 0.3411] vs tau and fixed L-BFGS iteration budget (cold start)")
print("# entries: barrier from D_tau  /  abs err of D_tau at 180 (eV)")
for kind in ('star','bondstar'):
    L180,e180,_=prob(180,kind); L90,e90,_=prob(90,kind)
    print(kind, "cluster sizes", sorted(L180.sizes))
    for tau in (1.0,0.5,0.2,0.1):
        row=f"  tau={tau:4.2f}:"
        for nit in (5,10,20,50,200,2000):
            a=fixed_iter(L180,tau,nit); b=fixed_iter(L90,tau,nit)
            row+=f"  n={nit}: {b[0]-a[0]:+.3f}/{a[0]-e180:+.2f}"
        print(row)
print("\n# warm start along a torsion scan (5 deg steps), tau=0.2, 5 iterations per geometry, bondstar")
z=None; prev=None
L,e,_=prob(180,'bondstar'); D,_,z,_=fixed_iter(L,0.2,2000); ref=D; 
for phi in range(175,85,-5):
    L,e,_=prob(phi,'bondstar'); D,_,z,_=fixed_iter(L,0.2,5,z0=z)
    Dc,_,_,_=fixed_iter(L,0.2,2000,z0=z)
    if phi%15==0: print("  phi=%3d  D(5 it, warm)-ref=%.4f   converged=%.4f   exact=%.4f"%(phi,D-ref,Dc-ref,e-exact_band(prob(180,'bondstar')[2],22)))
print("\n# Hellmann-Feynman (envelope) derivative dE/dphi = 2 tr(Pbar dH/dphi) vs finite difference of converged D_tau (tau=0.2, bondstar)")
for phi in (150,120,100):
    h=0.05
    Lp,_,Hp=prob(phi+h,'bondstar'); Lm,_,Hm=prob(phi-h,'bondstar'); L0,_,H0=prob(phi,'bondstar')
    D0,_,z,_=fixed_iter(L0,0.2,3000); nx=L0.off[-1]
    Pbar=L0.dual(z[:nx],z[nx],0.2)[3]
    hf=2*np.sum(Pbar*(Hp-Hm))/(2*h)
    Dp=fixed_iter(Lp,0.2,3000,z0=z)[0]; Dm=fixed_iter(Lm,0.2,3000,z0=z)[0]
    print("  phi=%d  HF=%.6f  FD=%.6f eV/deg"%(phi,hf,(Dp-Dm)/(2*h)))
print("time %.1fs"%(time.time()-t0))
