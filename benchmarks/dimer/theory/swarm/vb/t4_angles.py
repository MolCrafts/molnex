"""T4: geometry from Pauli-Gram vertex weights.  Atom A carries V = s (+) p (4-dim, O(3) acts as 1 (+) R: no frame).
Half-bond vector toward ligand k: h_k = (a, b n_k).  Orbital metric Xi = diag(xi_s, xi_p x3), xi = exp(-eps/theta).
Vertex generating function (z counts electrons on A, lam = bond weight):
     G(z) = det( 1 + z^2 Xi^2 + z lam Xi^(1/2) [sum_k h_k h_k^T] Xi^(1/2) )
Canonical weight for n_A electrons = coefficient [z^n_A] G  (mixed discriminant; lone pairs z^2, bond electron z).
E(geometry) = -theta ln [z^n_A]G.   Reference: exact tight-binding star AH_n (closed shell) with the same a:b = t_ss:t_sp.
"""
import numpy as np
from scipy.optimize import minimize_scalar

def vertex_coeffs(N, a, b, xs, xp, lam):
    """coefficients of z^k (k=0..8) of G(z), N = (n_lig,3) unit vectors."""
    Hm = np.hstack([np.full((len(N), 1), a), b * N])          # rows = h_k
    Xi = np.diag([xs, xp, xp, xp])
    Mt = lam * np.sqrt(Xi) @ Hm.T @ Hm @ np.sqrt(Xi)
    q = 16; zs = np.exp(2j * np.pi * np.arange(q) / q)
    vals = np.array([np.linalg.det(np.eye(4) + z * z * Xi @ Xi + z * Mt) for z in zs])
    return np.fft.fft(vals).real / q                             # c_k
def E_ens(N, nA, a, b, dsp_over_theta, lam=50.0):
    return -np.log(vertex_coeffs(N, a, b, np.exp(dsp_over_theta), 1.0, lam)[nA])
def E_tb(N, ne, tss, tsp, es, ep, eH):
    n = len(N); H = np.zeros((4 + n, 4 + n)); H[0, 0] = es; H[1:4, 1:4] = ep * np.eye(3)
    for k in range(n):
        H[4 + k, 4 + k] = eH; H[0, 4 + k] = H[4 + k, 0] = -tss
        H[1:4, 4 + k] = H[4 + k, 1:4] = -tsp * N[k]
    w = np.linalg.eigvalsh(H); return 2 * w[:ne // 2].sum()
def ah2(th): return np.array([[np.sin(th/2), 0, np.cos(th/2)], [-np.sin(th/2), 0, np.cos(th/2)]])
def ah3(beta): return np.array([[np.sin(beta)*np.cos(p), np.sin(beta)*np.sin(p), np.cos(beta)] for p in (0, 2*np.pi/3, 4*np.pi/3)])
def ah4(al):  # D2d: al = polar angle; tetrahedral at 54.74 deg, square planar at 90 deg
    return np.array([[np.sin(al)*np.cos(p), np.sin(al)*np.sin(p), s*np.cos(al)] for p, s in ((0,1),(np.pi,1),(np.pi/2,-1),(3*np.pi/2,-1))])
def argmin(f, lo, hi):
    xs = np.linspace(lo, hi, 721); v = np.array([f(x) for x in xs]); return np.degrees(xs[v.argmin()])

print("AH2 with 2 lone pairs (8 valence e): closed form  cos(th*) = -(a/b)^2 exp(-Dsp/theta)")
for d in [0.0, 0.5, 1.0, 1.386, 2.0, 4.0]:
    num = argmin(lambda t: E_ens(ah2(t), 6, 1.0, 1.0, d), np.radians(60), np.pi)
    print(f"  Dsp/theta={d:5.3f}: numeric {num:7.2f}  closed form {np.degrees(np.arccos(max(-1,-np.exp(-d)))):7.2f}")

print("\nWalsh table: equilibrium angle (deg).  TB: tss=tsp=2, eps_p=0, eps_H=-1, eps_s=-Dsp ; ensemble: a=b, theta=2 (Dsp/theta=Dsp/2)")
print(f"  {'system':28s} {'Dsp':>4s} {'TB exact':>9s} {'ensemble':>9s}")
for d in [1.0, 4.0, 8.0]:
    for lab, ne, nA in [("AH2 4e (BeH2-like)", 4, 2), ("AH2 6e (CH2 singlet-like)", 6, 4), ("AH2 8e (H2O-like)", 8, 6)]:
        tb = argmin(lambda t: E_tb(ah2(t), ne, 2, 2, -d, 0, -1), np.radians(60), np.pi)
        en = argmin(lambda t: E_ens(ah2(t), nA, 1, 1, d / 2), np.radians(60), np.pi)
        print(f"  {lab:28s} {d:4.1f} {tb:9.1f} {en:9.1f}")
    for lab, ne, nA in [("AH3 6e (BH3-like) HAH", 6, 3), ("AH3 8e (NH3-like) HAH", 8, 5)]:
        hah = lambda bdeg: np.degrees(np.arccos(1 - 1.5 * np.sin(np.radians(bdeg)) ** 2))
        tb = argmin(lambda t: E_tb(ah3(t), ne, 2, 2, -d, 0, -1), np.radians(40), np.pi / 2)
        en = argmin(lambda t: E_ens(ah3(t), nA, 1, 1, d / 2), np.radians(40), np.pi / 2)
        print(f"  {lab:28s} {d:4.1f} {hah(tb):9.1f} {hah(en):9.1f}")
    tb = argmin(lambda t: E_tb(ah4(t), 8, 2, 2, -d, 0, -1), np.radians(40), np.pi / 2)
    en = argmin(lambda t: E_ens(ah4(t), 4, 1, 1, d / 2), np.radians(40), np.pi / 2)
    print(f"  {'AH4 8e polar angle (54.74=Td)':28s} {d:4.1f} {tb:9.2f} {en:9.2f}")

print("\nAH4: Td vs square-planar energy difference (units theta for ensemble; eV-like for TB)")
print("   ensemble: E(D4h)-E(Td) =", E_ens(ah4(np.pi/2), 4, 1, 1, 1.0) - E_ens(ah4(np.arccos(1/np.sqrt(3))), 4, 1, 1, 1.0), " (finite: the n_A=4 coefficient also contains 1 lone pair + 2 bonds; the pure 4-bond term vanishes at D4h)")
print("   TB      : E(D4h)-E(Td) =", E_tb(ah4(np.pi/2), 8, 2, 2, -4, 0, -1) - E_tb(ah4(np.arccos(1/np.sqrt(3))), 8, 2, 2, -4, 0, -1))

print("\nvalence saturation: -ln[z^nA]G for AH_n, n=1..6 (A neutral C-like, 4 e; ligand directions = best-separated points)")
import itertools
pts = {1: [[0,0,1]], 2: [[0,0,1],[0,0,-1]], 3: ah3(np.pi/2), 4: ah4(np.arccos(1/np.sqrt(3))),
       5: [[0,0,1],[0,0,-1],[1,0,0],[-.5,.866,0],[-.5,-.866,0]], 6: [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]]}
for n in range(1, 7):
    N = np.array(pts[n], float); N /= np.linalg.norm(N, axis=1)[:, None]
    # grand sum over number of bonds: G at z=1 without lone pairs/xi: det(1 + lam M)
    Hm = np.hstack([np.ones((n, 1)), N]); lam = 50.0
    print(f"  n={n}: ln det(1+lam M) = {np.linalg.slogdet(np.eye(4)+lam*Hm.T@Hm)[1]:7.3f}   increment vs n-1 shown by difference; rank(M)={np.linalg.matrix_rank(Hm.T@Hm)}")
