"""Hueckel pi systems (t=-1, one orbital/site, half filling): LNR lower bound vs exact."""
import numpy as np, time
from lnr import *

def chain(n, ring=False, alt=0.0):
    nb=[[] for _ in range(n)]; H=np.zeros((n,n))
    for i in range(n-1+ring):
        j=(i+1)%n; t=-1.0*(1+alt*(1 if i%2==0 else -1))
        H[i,j]=H[j,i]=t; nb[i].append(j); nb[j].append(i)
    return H,nb

def run(name,H,nb,Ne=None,kinds=('bond','star','bondstar','shell2')):
    n=len(H); Ne=Ne or n; orbs=atom_orbs([1]*n); Ex=exact_band(H,Ne)
    row=f"{name:22s} exact={Ex:9.4f} |"
    res={}
    for k in kinds:
        sets={'bond':bond_sets,'star':star_sets,'bondstar':bondstar_sets,'shell2':shell2_sets}[k](nb)
        cl,_=clusters_from_atoms(sets,orbs)
        o=LNR(H,cl,Ne).solve()
        res[k]=o
        row+=f" {k}(max {max(map(len,cl))}): {o['D0']:9.4f} ({o['D0']-Ex:+.4f})"
    print(row); return Ex,res

t0=time.time()
print("# band energies in |t|; (..) = LNR - exact, always <= 0 (rigorous lower bound)")
E={}
for name,(H,nb) in dict(ethylene=chain(2), allyl_3site=chain(3), butadiene=chain(4), hexatriene=chain(6), octatetraene=chain(8),
        cyclobutadiene=chain(4,True), benzene=chain(6,True), ring8=chain(8,True), ring10=chain(10,True), ring14=chain(14,True)).items():
    Ne = 4 if name=='allyl_3site' else None
    E[name]=run(name,H,nb,Ne)
print("\n# delocalisation energy  E(butadiene)-2E(ethylene): exact %.4f"%(E['butadiene'][0]-2*E['ethylene'][0]))
for k in E['butadiene'][1]: print("   %-9s %.4f"%(k,E['butadiene'][1][k]['D0']-2*E['ethylene'][0]))
print("# aromatic vs antiaromatic per-site energy: exact benzene %.4f  CBD %.4f"%(E['benzene'][0]/6,E['cyclobutadiene'][0]/4))
for k in E['benzene'][1]: print("   %-9s benzene %.4f  CBD %.4f"%(k,E['benzene'][1][k]['D0']/6,E['cyclobutadiene'][1][k]['D0']/4))
print("\n# bond orders (2P_ij) butadiene exact vs star:")
H,nb=chain(4); P=exact_P(H,4); Ps=E['butadiene'][1]['star']['P']; Pb=E['butadiene'][1]['bondstar']['P']
print("   exact  b12=%.4f b23=%.4f | star b12=%.4f b23=%.4f | bondstar b12=%.4f b23=%.4f"%(2*P[0,1],2*P[1,2],2*Ps[0,1],2*Ps[1,2],2*Pb[0,1],2*Pb[1,2]))
print("\n# dimerised (gapped) 12-ring, alt=delta: convergence with cluster size")
for alt in (0.0,0.1,0.3,0.6):
    H,nb=chain(12,True,alt); run(f"ring12 alt={alt}",H,nb)
print("time %.1fs"%(time.time()-t0))
