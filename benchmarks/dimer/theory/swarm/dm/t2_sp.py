import numpy as np, time, spmodel
from spmodel import *
from lnr import *
t0=time.time()  # run with OMP_NUM_THREADS=1
def solve(sym,pos,bonds,kind,taus=(0.5,0.2,0.1,0.05,0.02)):
    H,nb,norb,Ne=build(sym,pos,bonds); orbs=atom_orbs(norb)
    sets={'bond':bond_sets,'star':star_sets,'bondstar':bondstar_sets,'shell2':shell2_sets}[kind](nb)
    cl,_=clusters_from_atoms(sets,orbs)
    o=LNR(H,cl,Ne).solve(taus=taus); return o['D0'],max(map(len,cl)),o
def ex(sym,pos,bonds):
    H,nb,norb,Ne=build(sym,pos,bonds); return exact_band(H,Ne)
for sg in (1.0,-1.0):
    spmodel.CHSIGN=sg
    print("CH sp sign",sg,"exact ethylene twist barrier:",[round(ex(*ethylene(t))-ex(*ethylene(0)),3) for t in (30,60,90)])
spmodel.CHSIGN=1.0
print("\n# ethylene twist (12 orbitals). clusters: bond (max 8 orb), star (10 orb)")
print(" twist   exact     bond      star")
ref={k:solve(*ethylene(0),k)[0] for k in ('bond','star')}; e0=ex(*ethylene(0))
print("  abs E(0): exact %.4f bond %.4f star %.4f"%(e0,ref['bond'],ref['star']))
for t in (15,30,45,60,75,90):
    g=ethylene(t)
    print("  %3d  %8.4f  %8.4f  %8.4f"%(t,ex(*g)-e0,solve(*g,'bond')[0]-ref['bond'],solve(*g,'star')[0]-ref['star']))
print("\n# methane-like: star cluster = whole molecule (trivially exact); bond clusters (5 orb) test saturation")
print(" umbrella angle  exact(rel)  bond(rel)")
e0=ex(*methane()); b0=solve(*methane(),'bond')[0]
print("  abs: exact %.4f  bond %.4f"%(e0,b0))
for th in (90,100,109.4712,120,130):
    g=methane(th); print("  %7.2f  %8.4f  %8.4f"%(th,ex(*g)-e0,solve(*g,'bond')[0]-b0))
print(" scissor HCH   exact(rel)  bond(rel)")
for a in (60,80,95,109.4712,125,140):
    g=ch2_scissor(a); print("  %7.2f  %8.4f  %8.4f"%(a,ex(*g)-e0,solve(*g,'bond')[0]-b0))
print("\n# butadiene C4H6 sp model (22 orbitals): torsion about central bond; star (max 13 orb), bondstar (max 18)")
r180={k:solve(*butadiene(180),k) for k in ('star','bondstar')}; e180=ex(*butadiene(180))
print("  abs E(180): exact %.4f star %.4f (%+.4f) bondstar %.4f (%+.4f)"%(e180,r180['star'][0],r180['star'][0]-e180,r180['bondstar'][0],r180['bondstar'][0]-e180))
print("  phi   exact     star    bondstar")
for p in (180,150,120,90,60,30,0):
    g=butadiene(p)
    print("  %3d  %8.4f %8.4f %8.4f"%(p,ex(*g)-e180,solve(*g,'star')[0]-r180['star'][0],solve(*g,'bondstar')[0]-r180['bondstar'][0]))
print("time %.1fs"%(time.time()-t0))
