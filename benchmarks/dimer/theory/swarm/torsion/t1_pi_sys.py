import numpy as np
from lib import chain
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
def systems():
    return [("ethylene", chain(2)), ("butadiene", chain(4)), ("hexatriene", chain(6)), ("octatetraene", chain(8)), ("benzene", chain(6, True)),
            ("cyclobutadiene", chain(4, True)), ("naphthalene", naph()), ("C8 ring", chain(8, True)), ("C4+C4", two(chain(4, True))), ("C4 one sign flip", flux4())] + \
           [("but twist %d" % a, tw_but(np.cos(np.radians(a)))) for a in (0, 30, 60, 90)] + [("biphenyl %d" % a, biphenyl(np.cos(np.radians(a)))) for a in (0, 30, 60, 90)]
