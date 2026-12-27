"""1. gauge / uniqueness / smoothness / covariant content of the optimal bond-pattern certificate."""
import numpy as np, sys
from plib import *
rng = np.random.default_rng(1)
print('## (a) flat valley of the UNRESTRICTED problem: Lam = |X| + Z, Z anticommuting with sign(X), gives G = Tr|X| exactly')
s = Sys(*ethylene(20.0), opt=False); w, v = np.linalg.eigh(s.X); absX = (v * np.abs(w)) @ v.T; o = v[:, w < 0]; u = v[:, w > 0]
for sc in (0.0, 0.3, 1.0, 1.4):
    K = rng.standard_normal((o.shape[1], u.shape[1])); Z = o @ K @ u.T; Z = Z + Z.T; Z *= sc / np.abs(np.linalg.eigvalsh(Z)).max()
    L = absX + Z; print('   |Z|_2 = %.2f eV   lam_min(Lam) %.3f   G - Tr|X| = %+.2e' % (sc, np.linalg.eigvalsh(L)[0], G_U(s.X, L)[0] - np.abs(w).sum()))
print('   -> dimension of exactly flat family = n_occ*n_virt = %d of %d parameters; the optimum is a face, not a point.' % (o.shape[1] * u.shape[1], s.n * (s.n + 1) // 2))

print('\n## (b) bond pattern: where does the un-gauged optimum sit?  lam_min(Lam_tau) and stiffest curvature vs tau')
for name, f in (('ethylene', ethylene), ('butadiene', butadiene), ('propene', propene), ('methanol', methanol), ('alkane6', lambda: alkane(6))):
    row = []
    for tau in (1e-2, 1e-3, 1e-4, 1e-5):
        q = Sys(*f(), tau=tau); row.append('%.4f/%.0e' % (np.linalg.eigvalsh(q.Lam)[0], np.linalg.eigvalsh(q.Hs)[-1]))
    print('   %-10s lam_min/hess_max at tau=1e-2..1e-5: %s' % (name, '  '.join(row)))

def scan(name, geoms, xs, tau, mufun=None):
    Ls = []; Es = []; Ex = []; lm = []; hm = []; L0 = None
    for g in geoms:
        mu = MU if mufun is None else mufun(g)
        q = Sys(*g, tau=tau, mu=mu); Ls.append(q.Lam); Es.append(q.E); Ex.append(q.Eex); lm.append(np.linalg.eigvalsh(q.Lam)[0]); hm.append(np.linalg.eigvalsh(q.Hs)[[0, -1]])
    Ls = np.array(Ls); Es = np.array(Es); Ex = np.array(Ex); dx = xs[1] - xs[0]; nrm = np.linalg.norm(Ls[0])
    d1 = np.linalg.norm((Ls[2:] - Ls[:-2]).reshape(len(xs) - 2, -1), axis=1) / (2 * dx) / nrm
    d2 = np.linalg.norm((Ls[2:] - 2 * Ls[1:-1] + Ls[:-2]).reshape(len(xs) - 2, -1), axis=1) / dx**2 / nrm
    jump = np.linalg.norm((Ls[1:] - Ls[:-1]).reshape(len(xs) - 1, -1), axis=1) / nrm
    print('   %-34s tau %.0e  n=%3d  max step |dLam|/|Lam| %.4f  max |Lam\'| %.4f  max |Lam\'\'| %.5f (per unit^k)  lam_min range %.3f..%.3f  hess_max %.1e  bias(E-Eex) %.4f..%.4f eV, rel.-energy bias max %.2f kcal/mol'
          % (name, tau, len(xs), jump.max(), d1.max(), d2.max(), min(lm), max(lm), max(h[1] for h in hm), (Es - Ex).min(), (Es - Ex).max(), KCAL * np.ptp(Es - Ex)))
    return Ls, Es, Ex
print('\n## (c) continuity along scans (fixed mu=-9; units: deg or 0.01 A)')
for tau in (1e-2, 1e-3):
    x = np.arange(-20, 76, 1.0); scan('ethylene twist -20..75 deg', [ethylene(p) for p in x], x, tau)
    x = np.arange(1.20, 1.601, 0.01); scan('ethylene CC stretch 1.20..1.60', [ethylene(0, rcc=r) for r in x], x * 100, tau)
    x = np.arange(100, 131, 1.0); scan('ethylene HCH bend 100..130', [ethylene(0, hch=a) for a in x], x, tau)
    x = np.arange(0.95, 1.301, 0.01); scan('ethylene one CH stretch .95..1.30', [ethylene(0, rch1=r) for r in x], x * 100, tau)
    x = np.arange(0, 181, 3.0); scan('butadiene torsion 0..180', [butadiene(t) for t in x], x, tau)
    x = np.arange(0, 61, 2.0); scan('propene C=C twist 0..60', [propene(p) for p in x], x, tau)
    x = np.arange(0, 121, 3.0); scan('propene methyl rotation', [propene(0, t) for t in x], x, tau)
    x = np.arange(-30, 31, 2.0); scan('formaldehyde wag -30..30', [formaldehyde(a) for a in x], x, tau)
    x = np.arange(0, 181, 5.0); scan('methanol OH torsion', [methanol(t) for t in x], x, tau)

print('\n## (d) approach to gap closing: ethylene twist to 90 deg, mu = exact mid-gap of each geometry (both spins, eV)')
def midgap(g):
    H, _ = build(*g); w = np.linalg.eigvalsh(H); no = nelec(g[0]) // 2; return 0.5 * (w[no - 1] + w[no])
for tau in (1e-2, 1e-3):
    print('  tau = %.0e' % tau); prev = None
    for phi in (60, 80, 85, 88, 89, 89.5, 89.9, 89.99):
        g = ethylene(phi); mu = midgap(g); q = Sys(*g, tau=tau, mu=mu); le = np.linalg.eigvalsh(q.Lam); h = np.linalg.eigvalsh(q.Hs)
        g2 = ethylene(phi + 0.001); q2 = Sys(*g2, tau=tau, mu=midgap(g2), Lam0=q.Lam)
        print('   phi %6.2f  gap %.4f  E-Eex %+.5f  lam_min %.4f  hess max %.1e  |dLam/dphi|/|Lam| %.4f per deg   nit %d' % (phi, 2 * q.gap, q.E - q.Eex, le[0], h[-1], np.linalg.norm(q2.Lam - q.Lam) / 0.001 / np.linalg.norm(q.Lam), q.nit))

print('\n## (e) covariant content of the blocks (ethylene, tau=1e-3 and 1e-2). Bond frame: z along the bond')
def frame(z, xhint):
    z = unit(z); x = unit(xhint - (xhint @ z) * z); return np.array([x, np.cross(z, x), z])
def rot4(R): T = np.eye(4); T[1:, 1:] = R; return T
def loc_blocks(q):
    """ethylene: C0 atom block, C0-C1 pair block, C0-H2 pair block in local frames"""
    x = q.xyz; R = frame(x[1] - x[0], x[2] - x[3]); T = rot4(R)
    A = T @ q.blk(q.Lam, 0, 0) @ T.T; P = T @ q.blk(q.Lam, 0, 1) @ T.T
    Rh = frame(x[2] - x[0], x[1] - x[0]); Th = rot4(Rh); Hh = Th @ q.blk(q.Lam, 0, 2)
    return A, P, Hh, q.Lam[q.blocks[2][0], q.blocks[2][0]]
def sk_split(P):
    """two-centre (Slater-Koster, cylindrical about z) part of a 4x4 pair block in the bond frame, and the rest"""
    S = np.zeros((4, 4)); S[0, 0] = P[0, 0]; S[0, 3] = P[0, 3]; S[3, 0] = P[3, 0]; S[3, 3] = P[3, 3]; S[1, 1] = S[2, 2] = 0.5 * (P[1, 1] + P[2, 2]); return S, P - S
for tau in (1e-3, 1e-2):
    print('  tau=%.0e' % tau)
    for phi in (0, 30, 60):
        q = Sys(*ethylene(phi), tau=tau); A, P, Hh, hs = loc_blocks(q); S, Rm = sk_split(P)
        print('   phi=%2d  C block: ss %.3f sp=(%.3f %.3f %.3f) pp diag (%.3f %.3f %.3f) pp offdiag max %.3f' % (phi, A[0, 0], *A[0, 1:], *np.diag(A)[1:], np.abs(A[1:, 1:] - np.diag(np.diag(A)[1:])).max()))
        print('           CC block SK invariants: ss %.3f s-pz %.3f pz-s %.3f pp_sigma %.3f pp_pi(mean) %.3f | pi anisotropy (xx-yy)/2 %.3f, other non-SK max %.3f, non-SK norm fraction %.3f'
              % (S[0, 0], S[0, 3], S[3, 0], S[3, 3], S[1, 1], 0.5 * (P[1, 1] - P[2, 2]), np.abs(Rm - np.diag(np.diag(Rm))).max(), np.linalg.norm(Rm) / np.linalg.norm(P)))
        print('           CH block (H s with C s, p_perp1, p_perp2, p_sigma): %.3f %.3f %.3f %.3f   H scalar %.3f' % (Hh[0, 0], Hh[1, 0], Hh[2, 0], Hh[3, 0], hs))

print('\n## (f) how many independent components vary?  PCA over thermal ensembles (sigma 0.05 A, random twist 0..60), blocks in local frames')
def ens(nsamp, tau, sig=0.05):
    out = []
    while len(out) < nsamp:
        g = jitter(*ethylene(rng.uniform(0, 60)), sig, rng)
        try: q = Sys(*g, tau=tau)
        except AssertionError: continue
        w, v = np.linalg.eigh(q.X); Lx = (v * np.abs(w)) @ v.T; qq = Sys(*g, opt=False); qq.Lam = Lx
        qh = Sys(*g, opt=False); qh.Lam = q.X
        out.append([np.concatenate([b[np.triu_indices(4)] if i == 0 else np.ravel(b) for i, b in enumerate(loc_blocks(z))]) for z in (q, qq, qh)])
    return np.array(out)
def pca(M):
    M = M - M.mean(0); sv = np.linalg.svd(M, compute_uv=False)**2; c = np.cumsum(sv) / sv.sum()
    return [int(np.searchsorted(c, t) + 1) for t in (0.99, 0.999, 0.9999)], np.sqrt(sv.sum() / len(M))
for tau in (1e-2, 1e-3):
    E = ens(300, tau); sl = {'C atom block (10)': slice(0, 10), 'CC pair block (16)': slice(10, 26), 'CH pair block (4)': slice(26, 30), 'H scalar (1)': slice(30, 31)}
    print('  tau=%.0e  (12 internal dof + twist; #PCs for 99/99.9/99.99%% of variance, rms variation in eV)' % tau)
    for k, v in sl.items():
        r = [pca(E[:, j, v]) for j in range(3)]
        print('   %-20s Lam_opt: %s rms %.3f | exact |X| block: %s rms %.3f | H block itself: %s rms %.3f' % (k, r[0][0], r[0][1], r[1][0], r[1][1], r[2][0], r[2][1]))
    # non-SK fraction in ensemble
    fr = []
    for e in E[:, 0, 10:26]:
        P = e.reshape(4, 4); fr.append(np.linalg.norm(sk_split(P)[1]) / np.linalg.norm(P))
    print('   CC pair block non-two-centre norm fraction over ensemble: mean %.3f max %.3f' % (np.mean(fr), np.max(fr)))
