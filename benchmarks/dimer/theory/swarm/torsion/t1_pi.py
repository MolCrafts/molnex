"""pi systems at mu=0 (half filling, alternant), energy per spin: exact | atom-pinched | old pair corr | Krylov-2 on M | share-optimised star | MM sweeps."""
import numpy as np
from lib import *
def biphenyl(c):
    H = np.zeros((12, 12)); H[:6, :6] = chain(6, True); H[6:, 6:] = chain(6, True); H[0, 6] = H[6, 0] = -c; return H
def tw_but(c):
    H = chain(4); H[1, 2] = H[2, 1] = -c; return H
def naph():
    H = np.zeros((10, 10))
    for i, j in [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,9),(9,0),(4,9)]: H[i, j] = H[j, i] = -1
    return H
def flux4():
    H = chain(4, True); H[0, 3] = H[3, 0] = 1; return H
def two(Ha):
    n = len(Ha); H = np.zeros((2 * n, 2 * n)); H[:n, :n] = Ha; H[n:, n:] = Ha; return H
print("%-18s %8s %8s %8s %8s %8s %8s | star MM sweeps 1,2,4,8" % ("system", "exact", "atom", "pair2", "Kry2", "Kry3", "star*"))
for name, H in [("ethylene", chain(2)), ("butadiene", chain(4)), ("hexatriene", chain(6)), ("octatetraene", chain(8)), ("benzene", chain(6, True)),
                ("cyclobutadiene", chain(4, True)), ("naphthalene", naph()), ("C8 ring", chain(8, True)), ("C4+C4", two(chain(4, True))), ("C4 one sign flip", flux4())] + \
               [("but twist %d" % a, tw_but(np.cos(np.radians(a)))) for a in (0, 30, 60, 90)] + [("biphenyl %d" % a, biphenyl(np.cos(np.radians(a)))) for a in (0, 30, 60, 90)]:
    n = len(H); bl = [[i] for i in range(n)]; ex = -0.5 * np.abs(np.linalg.eigvalsh(H)).sum()
    g = share_min(H, bl)[0]; mm = share_mm(H, bl, 8)
    print("%-18s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f | %s" % (name, ex, -0.5 * atom_level(H, bl), -0.5 * pair2(H, bl), -0.5 * krylov2(H, bl), -0.5 * krylov2(H, bl, 3), -0.5 * g, " ".join("%.4f" % (-0.5 * mm[k]) for k in (1, 2, 4, 8))))
