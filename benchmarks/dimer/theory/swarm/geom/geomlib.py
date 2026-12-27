import numpy as np
from lib import *
from spmodel import *
def united(species, bonds, blocks):
    grp = {i: [i] for i, s in enumerate(species) if s != 'H'}
    for i, j in bonds:
        if species[i] == 'H': grp[j].append(i)
        elif species[j] == 'H': grp[i].append(j)
    return [sorted(sum([blocks[a] for a in g], [])) for g in grp.values()]
def butadiene(tau_deg, r1=1.34, r2=1.46, rch=1.09):
    # C1=C2-C3=C4, torsion tau about C2-C3 (180 = s-trans). build with internal coords, all angles 120
    def place(a, b, c, r, ang, dih):
        bc = c-b; bc /= np.linalg.norm(bc); n = np.cross(b-a, bc); n /= np.linalg.norm(n); m = np.cross(n, bc)
        ang, dih = np.radians(ang), np.radians(dih)
        return c + r*(-bc*np.cos(ang) + m*np.sin(ang)*np.cos(dih) + n*np.sin(ang)*np.sin(dih))
    c2 = np.zeros(3); c3 = np.array([r2, 0, 0.]); dummy = np.array([0, 1., 0])
    c1 = place(dummy+c3, c3, c2, r1, 120, 0.0)
    c4 = place(c1, c2, c3, r1, 120, tau_deg)
    h2 = place(c4, c3, c2, rch, 120, 180.0+0)   # on C2, opposite side of C1
    h2 = c2 + rch*(-( (c1-c2)/np.linalg.norm(c1-c2) + (c3-c2)/np.linalg.norm(c3-c2)))
    h3 = c3 + rch*(-( (c4-c3)/np.linalg.norm(c4-c3) + (c2-c3)/np.linalg.norm(c2-c3)))
    h1a = place(c3, c2, c1, rch, 120, 0.0); h1b = place(c3, c2, c1, rch, 120, 180.0)
    h4a = place(c2, c3, c4, rch, 120, 0.0); h4b = place(c2, c3, c4, rch, 120, 180.0)
    sp = ['C']*4 + ['H']*6
    return sp, [c1, c2, c3, c4, h1a, h1b, h2, h3, h4a, h4b], [(0, 1), (1, 2), (2, 3), (0, 4), (0, 5), (1, 6), (2, 7), (3, 8), (3, 9)]
