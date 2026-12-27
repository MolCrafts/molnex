"""Fused ring systems: how far does a truncated cycle product go?  Exact zeta = det(I-R)."""
import numpy as np
from lib import *
def pah(centres):
    a1 = np.array([np.sqrt(3), 0]); a2 = np.array([np.sqrt(3)/2, 1.5]); pts = {}; edges = set()
    for (m, n) in centres:
        c = m*a1 + n*a2; ids = []
        for k in range(6):
            p = c + np.array([np.sin(k*np.pi/3), np.cos(k*np.pi/3)]); key = (round(p[0], 3), round(p[1], 3))
            ids.append(pts.setdefault(key, len(pts)))
        for k in range(6): edges.add(tuple(sorted((ids[k], ids[(k+1) % 6]))))
    return from_edges(len(pts), sorted(edges))
mols = [("naphthalene", pah([(0,0),(1,0)])), ("anthracene", pah([(0,0),(1,0),(2,0)])), ("phenanthrene", pah([(0,0),(1,0),(1,1)])),
        ("pyrene", pah([(0,0),(1,0),(0,1),(1,-1)])), ("tetracene", pah([(i,0) for i in range(4)])),
        ("coronene", pah([(0,0),(1,0),(0,1),(-1,0),(0,-1),(1,-1),(-1,1)])), ("azulene", azulene()), ("pentalene", pentalene()),
        ("biphenylene-like 6-4-6", None)]
# biphenylene: two benzenes joined by two bonds forming a 4-ring
e = [(i,(i+1)%6) for i in range(6)] + [(6+i, 6+(i+1)%6) for i in range(6)] + [(0,6),(1,11)]
mols[-1] = ("biphenylene", from_edges(12, e))
print(f"{'system':13s} {'N':>3s} {'exact':>9s} {'tree':>9s} {'faces':>9s} {'cyc<=10':>9s} {'cyc<=14':>9s} {'allcyc':>9s} {'ncyc':>5s} {'zeta':>9s} | star*(atom cert)")
from scipy.optimize import minimize
def star(H):
    n = len(H)
    def G(s):
        l = np.exp(s); return 0.5*l.sum() + (H**2/(l[:, None]+l[None, :])).sum()
    return np.trace(H) - minimize(G, np.zeros(n), method='L-BFGS-B', options=dict(maxiter=5000, ftol=1e-15, gtol=1e-10)).fun
for name, H in mols:
    E, mu, gap = exact(H); b = BZ(H, mu); kw = dict(mu=mu, ny=48)
    allc = b.cycles(lmax=18 if len(H) > 20 else None)
    minl = min(len(c) for c in allc)
    faces = [c for c in allc if len(c) <= (7 if name != 'biphenylene' else 6)]
    row = [energy(H, loops=None, **kw), energy(H, loops='cycles', cyc=faces, **kw),
           energy(H, loops='cycles', cyc=[c for c in allc if len(c) <= 10], **kw),
           energy(H, loops='cycles', cyc=[c for c in allc if len(c) <= 14], **kw), energy(H, loops='cycles', cyc=allc, **kw)]
    print(f"{name:13s} {len(H):3d} {E:9.4f} " + " ".join(f"{v:9.4f}" for v in row) + f" {len(allc):5d} {energy(H, loops='exact', **kw):9.4f} | {star(H):9.4f}", flush=True)
