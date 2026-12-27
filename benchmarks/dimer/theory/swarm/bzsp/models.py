"""toy sp tight-binding geometries (parameters from ../geom/spmodel.py) with optional distance scaling / smooth cutoff"""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'geom'))
from spmodel import ES, EP, EH, CH, CC, ethylene, xh_n
from geomlib import butadiene
R0 = {'CC': 1.40, 'CH': 1.09}
def switch(r, r1, r2):
    """C-infinity switch: 1 for r<=r1, 0 for r>=r2"""
    x = np.clip((r-r1)/(r2-r1), 0, 1)
    f = lambda t: np.where(t > 0, np.exp(-1/np.maximum(t, 1e-300)), 0.0)
    return f(1-x)/(f(1-x)+f(x))
def build(species, xyz, bonds, es=ES, ep=EP, beta=None, cut=None):
    """as spmodel.build; beta: hop *= exp(-beta (r-r0)); cut=(r1 factor, r2 factor) smooth switch in units of r0"""
    blocks = []; k = 0
    for s in species:
        m = 1 if s == 'H' else 4; blocks.append(list(range(k, k+m))); k += m
    H = np.zeros((k, k))
    for s, b in zip(species, blocks):
        if s == 'H': H[b[0], b[0]] = EH
        else:
            H[b[0], b[0]] = es
            for a in b[1:]: H[a, a] = ep
    xyz = np.asarray(xyz, float)
    for i, j in bonds:
        if species[i] == 'H': i, j = j, i
        l = xyz[j] - xyz[i]; r = np.linalg.norm(l); l = l/r; bi, bj = blocks[i], blocks[j]
        r0 = R0['CH'] if species[j] == 'H' else R0['CC']
        f = 1.0 if beta is None else np.exp(-beta*(r-r0))
        if cut is not None: f = f*switch(r, cut[0]*r0, cut[1]*r0)
        if species[j] == 'H':
            B = np.zeros((4, 1)); B[0, 0] = CH['ss']; B[1:, 0] = CH['sp']*l
        else:
            B = np.zeros((4, 4)); B[0, 0] = CC['ss']; B[0, 1:] = CC['sp']*l; B[1:, 0] = -CC['sp']*l
            B[1:, 1:] = np.outer(l, l)*(CC['pps']-CC['ppp']) + np.eye(3)*CC['ppp']
        H[np.ix_(bi, bj)] = f*B; H[np.ix_(bj, bi)] = f*B.T
    return H, blocks
def place(a, b, c, r, ang, dih):
    bc = c-b; bc = bc/np.linalg.norm(bc); n = np.cross(b-a, bc); n /= np.linalg.norm(n); m = np.cross(n, bc)
    ang, dih = np.radians(ang), np.radians(dih)
    return c + r*(-bc*np.cos(ang) + m*np.sin(ang)*np.cos(dih) + n*np.sin(ang)*np.sin(dih))
def propene(tau, r1=1.34, r2=1.50, rch=1.09):
    """C0=C1-C2H3; tau = methyl rotation (0: one H eclipses C=C)"""
    c1 = np.zeros(3); c2 = np.array([r2, 0, 0.]); c0 = place(np.array([0, 1., 0])+c2, c2, c1, r1, 120, 0.0)
    h0a = place(c2, c1, c0, rch, 120, 0.0); h0b = place(c2, c1, c0, rch, 120, 180.0)
    h1 = c1 + rch*(-((c0-c1)/np.linalg.norm(c0-c1) + (c2-c1)/np.linalg.norm(c2-c1)))
    hm = [place(c0, c1, c2, rch, 109.47, tau+k*120.0) for k in range(3)]
    return ['C']*3+['H']*6, [c0, c1, c2, h0a, h0b, h1]+hm, [(0, 1), (1, 2), (0, 3), (0, 4), (1, 5), (2, 6), (2, 7), (2, 8)]
def ring_cnhn(n, rs, rch=1.09, pucker=0.0):
    """C_nH_n ring with consecutive CC bond lengths rs (len n, closed polygon with equal exterior angles), pucker z=+-p"""
    ang = 2*np.pi/n; p = np.zeros(2); pts = []; th = 0.0
    for k in range(n):
        pts.append(p.copy()); p = p + rs[k]*np.array([np.cos(th), np.sin(th)]); th += ang
    pts = np.array(pts); pts -= pts.mean(0)
    C = np.array([[x, y, pucker*(-1)**k] for k, (x, y) in enumerate(pts)])
    Hs = []
    for k in range(n):
        a = C[k]-C[k-1]; b = C[k]-C[(k+1) % n]; d = a/np.linalg.norm(a)+b/np.linalg.norm(b); Hs.append(C[k]+rch*d/np.linalg.norm(d))
    bonds = [(k, (k+1) % n) for k in range(n)] + [(k, n+k) for k in range(n)]
    return ['C']*n+['H']*n, list(C)+Hs, bonds
def tet(theta_deg):
    t = np.radians(theta_deg/2)
    return [[np.sin(t), 0, np.cos(t)], [-np.sin(t), 0, np.cos(t)], [0, np.sin(t), -np.cos(t)], [0, -np.sin(t), -np.cos(t)]]
def nelec(species): return sum(1 if s == 'H' else 4 for s in species)
def propene_twist(phi, r1=1.34, r2=1.50, rch=1.09):
    """propene with the =CH2 group rotated by phi about C=C"""
    sp, xyz, bonds = propene(0.0, r1, r2, rch); c0, c1, c2 = xyz[:3]
    xyz[3] = place(c2, c1, c0, rch, 120, phi); xyz[4] = place(c2, c1, c0, rch, 120, 180.0+phi)
    return sp, xyz, bonds
def polyene(n, tors=None, r1=1.34, r2=1.46, rch=1.09):
    """all-trans C_nH_{n+2}; tors = {bond index k (between C_k and C_k+1): dihedral C_{k-1} C_k C_{k+1} C_{k+2}}"""
    tors = tors or {}; rr = lambda k: r1 if k % 2 == 0 else r2
    C = [np.array([0, 1., 0]), np.zeros(3)]; C[0] = place(np.array([1., 1, 0]), np.array([rr(0), 0, 0.]), C[1], rr(0), 120, 0.0)
    C = [C[0], np.zeros(3), None]; C[1] = np.zeros(3)
    C = [place(np.array([0, 1., 0])+np.array([rr(0), 0, 0.]), np.array([rr(0), 0, 0.]), np.zeros(3), 1.0, 120, 0.0)]  # dummy for dihedral reference
    c0 = np.zeros(3); c1 = np.array([rr(0), 0, 0.]); Cs = [c0, c1]
    prev = c0 + np.array([-0.5, 0.866, 0])          # dummy atom defining the plane (trans to C2)
    for k in range(1, n-1):
        a = prev if k == 1 else Cs[k-2]
        Cs.append(place(a, Cs[k-1], Cs[k], rr(k), 120, tors.get(k, 180.0) if k > 1 else 180.0))
    Hs = []; bonds = [(k, k+1) for k in range(n-1)]
    Hs += [place(Cs[2], Cs[1], Cs[0], rch, 120, 0.0), place(Cs[2], Cs[1], Cs[0], rch, 120, 180.0)]; bonds += [(0, n), (0, n+1)]
    for k in range(1, n-1):
        d = -((Cs[k-1]-Cs[k])/np.linalg.norm(Cs[k-1]-Cs[k]) + (Cs[k+1]-Cs[k])/np.linalg.norm(Cs[k+1]-Cs[k]))
        Hs.append(Cs[k] + rch*d/np.linalg.norm(d)); bonds.append((k, n+len(Hs)-1))
    Hs += [place(Cs[n-3], Cs[n-2], Cs[n-1], rch, 120, 0.0), place(Cs[n-3], Cs[n-2], Cs[n-1], rch, 120, 180.0)]
    bonds += [(n-1, n+len(Hs)-2), (n-1, n+len(Hs)-1)]
    return ['C']*n + ['H']*len(Hs), Cs+Hs, bonds
