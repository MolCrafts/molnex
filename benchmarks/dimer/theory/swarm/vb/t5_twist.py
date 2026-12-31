"""T5: torsion / conjugation from the matrix ensemble on atom-trees, Z = det(1 - iH) = det(1+H^2)^(1/2),
H = 'amplitude' matrix: C carries (s,p), H carries s.  sigma half-bond (a, b n); pi block = sqrt(w_pi) (1 - n n^T) on p.
E = -theta ln Z.  No frames: the pi direction is whatever the Pauli determinant leaves free.
Reference shape: tight-binding band energy of the same H used as a hopping matrix (closed shell)."""
import numpy as np
a, b = np.sqrt(1/3), np.sqrt(2/3)
def build(pos, isC, bonds):
    dims = [4 if c else 1 for c in isC]; off = np.concatenate([[0], np.cumsum(dims)]); H = np.zeros((off[-1], off[-1]))
    for i, j, ws, wp in bonds:
        n = pos[j] - pos[i]; n /= np.linalg.norm(n)
        hi = np.concatenate([[a], b * n]) if isC[i] else np.ones(1)
        hj = np.concatenate([[a], -b * n]) if isC[j] else np.ones(1)
        blk = np.sqrt(ws) * np.outer(hi, hj)
        if wp > 0: blk[1:, 1:] += np.sqrt(wp) * (np.eye(3) - np.outer(n, n))
        H[off[i]:off[i+1], off[j]:off[j+1]] = blk; H[off[j]:off[j+1], off[i]:off[i+1]] = blk.T
    return H
lnZ = lambda H: 0.5 * np.linalg.slogdet(np.eye(len(H)) + H @ H)[1]
def tb(H, ne): w = np.linalg.eigvalsh(-H); return 2 * w[:ne // 2].sum()
def rot(axis, ang):
    axis = axis / np.linalg.norm(axis); K = np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
c, s = np.cos(np.radians(60)), np.sin(np.radians(60))
def ethylene(phi, ws=np.e**6, wp=np.e**3, wh=np.e**5):
    pos = [np.zeros(3), np.array([1.34, 0, 0]), np.array([-c, s, 0]), np.array([-c, -s, 0])]
    R = rot(np.array([1., 0, 0]), phi)
    pos += [pos[1] + R @ np.array([c, s, 0]), pos[1] + R @ np.array([c, -s, 0])]
    return build(np.array(pos), [1,1,0,0,0,0], [(0,1,ws,wp),(0,2,wh,0),(0,3,wh,0),(1,4,wh,0),(1,5,wh,0)])
print("ethylene twist (weights: ln w_sigma=6, ln w_pi=3, ln w_CH=5; energies in units of theta)")
print("  phi   E_ens-E(0)   pi-order(dlnZ/dln w_pi)   TB(E-E0, arbitrary hopping units)")
H0 = ethylene(0)
for phi in [0, 15, 30, 45, 60, 75, 90]:
    H = ethylene(np.radians(phi)); h = 1e-5
    bo = (lnZ(ethylene(np.radians(phi), wp=np.e**3 * (1 + h))) - lnZ(H)) / h
    Ht, H0t = ethylene(np.radians(phi), 4, 1, 4), ethylene(0, 4, 1, 4)
    print(f"  {phi:3d}  {-(lnZ(H)-lnZ(H0)):9.4f}   {bo:9.4f}    {tb(Ht,12)-tb(H0t,12):9.4f}")
print("  -> barrier ~ ln w_pi =3 (loss of the pi pair); fit to cos^2:",)
E = np.array([-(lnZ(ethylene(np.radians(p))) - lnZ(H0)) for p in range(0, 91, 5)]); x = np.sin(np.radians(np.arange(0, 91, 5))) ** 2
print("     max dev from E90*sin^2(phi):", np.abs(E - E[-1] * x).max(), " E90 =", E[-1])

def butadiene(phi, wd=np.e**3, wsing=np.e**3, ws=np.e**6, wh=np.e**5):
    """trans-butadiene, twist about central C2-C3 by phi.  pi weight on all three CC bonds (same intrinsic weight):
    single/double character must emerge from competition."""
    C2 = np.zeros(3); C3 = np.array([1.46, 0, 0]); C1 = C2 + np.array([-c, s, 0]) * 1.34; H2 = C2 + np.array([-c, -s, 0])
    H1a = C1 + np.array([-1, 0, 0.]); H1b = C1 + np.array([c, s, 0])
    R = rot(np.array([1., 0, 0]), phi)
    C4 = C3 + R @ (np.array([c, -s, 0]) * 1.34); H3 = C3 + R @ np.array([c, s, 0])
    H4a = C4 + R @ np.array([1, 0, 0.]); H4b = C4 + R @ np.array([-c, -s, 0])
    pos = np.array([C1, C2, C3, C4, H1a, H1b, H2, H3, H4a, H4b])
    bonds = [(0,1,ws,wd),(1,2,ws,wsing),(2,3,ws,wd),(0,4,wh,0),(0,5,wh,0),(1,6,wh,0),(2,7,wh,0),(3,8,wh,0),(3,9,wh,0)]
    return build(pos, [1]*4 + [0]*6, bonds)
print("\nbutadiene, same intrinsic pi weight on all CC bonds; pi orders from d lnZ/d ln w_pi; torsion about the central bond")
def orders(phi):
    out = []
    for k in range(3):
        h = 1e-5; args = [np.e**3] * 2
        Hp = butadiene(phi, wd=np.e**3 * (1 + h) if k != 1 else np.e**3, wsing=np.e**3 * (1 + h) if k == 1 else np.e**3)
        g = (lnZ(Hp) - lnZ(butadiene(phi))) / h
        out.append(g / 2 if k != 1 else g)
    return out
for phi in [0, 30, 60, 90, 180]:
    o = orders(np.radians(phi))
    print(f"  phi={phi:3d}  E-E(0) = {-(lnZ(butadiene(np.radians(phi)))-lnZ(butadiene(0))):8.4f} theta   pi orders: terminal {o[0]:.3f}  central {o[1]:.3f}")
print("  (Hueckel pi bond orders: 0.894 / 0.447; Pauling-matching orders at w=e^3: see t2)")
