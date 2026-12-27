"""Variational coupling to electrostatics: E = min_P 2tr(PH) + 1/2 dn^T gamma dn + vext.dn  (convex in P)
   = max_{v, split, mu} [ mu Ne + 2 sum_c phi(H_c[H+v-mu]) - v.n0 - 1/2 (v-vext)^T gamma^-1 (v-vext) ]  (concave).
Reference: same functional with ONE global cluster (= exact SCC tight binding)."""
import numpy as np, time
from spmodel import *
from lnr import *
t0=time.time()
def gamma(sym,pos,U=dict(C=10.0,H=12.8)):
    pos=np.asarray(pos); n=len(sym); g=np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if i==j: g[i,i]=U[sym[i]]
            else:
                a=14.4/(0.5*(U[sym[i]]+U[sym[j]])); g[i,j]=14.4/np.sqrt(np.sum((pos[i]-pos[j])**2)+a*a)
    return g
def setup(phi,shift=-4.0):
    sym,pos,bonds=butadiene(phi); H,nb,norb,Ne=build(sym,pos,bonds); orbs=atom_orbs(norb)
    H[np.ix_(orbs[3],orbs[3])]+=shift*np.eye(4)      # make C4 'oxygen-like' (acrolein-like polar conjugated)
    at=np.concatenate([[i]*len(o) for i,o in enumerate(orbs)])
    return sym,np.asarray(pos),H,nb,orbs,Ne,at
def run(phi,kind,F=0.0,taus=(0.5,0.2,0.1,0.05)):
    sym,pos,H,nb,orbs,Ne,at=setup(phi)
    if kind=='exact': cl=[np.arange(len(H))]
    else: cl,_=clusters_from_atoms({'star':star_sets,'bondstar':bondstar_sets}[kind](nb),orbs)
    n0=np.array([4.0 if s=='C' else 1.0 for s in sym])
    es=dict(gamma=gamma(sym,pos),n0=n0,atoms=at,vext=-F*pos[:,0])
    o=LNR(H,cl,Ne).solve(taus=taus,es=es,maxiter=1500)
    q=n0-o['nA']; return o['D0'],q,pos,o
print("# polar butadiene-like C4H6 (C4 onsite -4 eV), SCC electrostatics (Klopman-Ohno gamma)")
for phi in (180,90):
    print(f"phi={phi}")
    base={}
    for k in ('exact','star','bondstar'):
        E,q,pos,o=run(phi,k); base[k]=(E,q)
        print("  %-8s E=%10.4f  q(C1..C4)= %s  dipole_x=%.4f eA  (nit %d, incons %.1e)"%(k,E,np.round(q[:4],4),q@pos[:,0],o['nit'],o['incons']))
    F=0.5   # V/A along x
    for k in ('exact','star','bondstar'):
        E,q,pos,o=run(phi,k,F=F)
        dmu=(q-base[k][1])@pos[:,0]
        print("  %-8s field 0.5 V/A: dE=%.5f  induced dipole=%.4f eA  alpha_xx=%.4f eA^2/V"%(k,E-base[k][0],dmu,dmu/F))
print("# torsion barrier E(90)-E(180) with SCC:")
for k in ('exact','star','bondstar'):
    print("  %-8s %.4f"%(k,run(90,k)[0]-run(180,k)[0]))
print("\n# polar dimer A-B (one orbital each, t=-1, eps_B-eps_A=Delta, U=4, gamma_AB=2): single cluster = exact by construction")
for D in (0,1,3):
    H=np.array([[0,-1.],[-1,-D]]); g=np.array([[4,2.],[2,4]])
    o=LNR(H,[np.arange(2)],2).solve(es=dict(gamma=g,n0=np.ones(2),atoms=np.arange(2)))
    # brute force: P = [[c^2,cs],[cs,s^2]]
    th=np.linspace(0,np.pi/2,200001); c,s=np.cos(th),np.sin(th); n=np.stack([2*c*c,2*s*s]); dn=n-1
    Eb=2*(2*c*s*(-1)+s*s*(-D))+0.5*np.einsum('ik,ij,jk->k',dn,g,dn); k=Eb.argmin()
    print("  Delta=%d: LNR E=%.5f q_B=%.4f | brute E=%.5f q_B=%.4f"%(D,o['D0'],1-o['nA'][1],Eb[k],1-n[1,k]))
print("time %.1fs"%(time.time()-t0))
