"""quadrature node count needed for relative energies, and operation counts. toy sp TB (eV)"""
import numpy as np, time
from scipy.optimize import least_squares
from bzlib import *
from models import *
KCAL = 23.0605
# ---------- node sets ----------
def gl_nodes(n, c=4.0, p=3): return nodes(n, c, p)
def logtrap(n, ymin, ymax):
    u = np.linspace(np.log(ymin), np.log(ymax), n); h = u[1]-u[0]; y = np.exp(u); return y, y*h
def fitted(n, a, b, nx=300):
    """min-max-ish (least squares on relative error) quadrature for  sum_j w_j log(1+x^2/y_j^2) = pi |x|,  x in [a,b]"""
    x = np.exp(np.linspace(np.log(a), np.log(b), nx))
    def res(p):
        y = np.exp(p[:n]); w = np.exp(p[n:]); return (np.log1p(x[:, None]**2/y[None]**2) @ w)/(np.pi*x) - 1
    best = None
    for lo, hi in ((0.05, 3.0), (0.1, 2.0), (0.02, 5.0), (0.2, 1.5)):
        y0, w0 = logtrap(n, lo*a, hi*b)
        s = least_squares(res, np.concatenate([np.log(y0), np.log(w0)]), method='lm', xtol=1e-15, ftol=1e-15, max_nfev=20000)
        e = np.abs(res(s.x)).max()
        if best is None or e < best[0]: best = (e, s.x)
    return np.exp(best[1][:n]), np.exp(best[1][n:]), best[0]
# ---------- test set: relative energies (pairs of geometries) ----------
def cases():
    out = []
    for nm, f, ga, gb, nel, ring in (('ethylene 0->60', lambda p: build(*ethylene(p)), 0, 60, 12, None), ('ethylene 0->90', lambda p: build(*ethylene(p)), 0, 90, 12, None),
                                    ('butadiene 180->90', lambda t: build(*butadiene(t)), 180, 90, 22, None),
                                    ('octatetraene 180->120', lambda t: build(*polyene(8, {3: t})), 180, 120, 42, None),
                                    ('CH4 109->125', lambda t: build(*xh_n(tet(t))), 109.47, 125, 8, None),
                                    ('benzene Kekule .04', lambda d: build(*ring_cnhn(6, [1.40-d, 1.40+d]*3), beta=2.0), 0.0, 0.04, 30, [tuple(range(6))])):
        out.append((nm, f(ga), f(gb), nel, ring))
    return out
CASES = cases()
def rel_errors(nw, T=None):
    errs = []
    for nm, (Ha, bl), (Hb, _), nel, ring in CASES:
        d = []
        for H in (Ha, Hb):
            Ee, mu, w = exact_E(H, None, nel)
            d.append(energy(H, None, bl, nel, mu, T=T, loops='cycles' if ring else None, cycles=ring, nodes_w=nw) - Ee)
        errs.append((d[1]-d[0])*KCAL)
    return errs
if __name__ == '__main__':
    print('spectral range of X = H - mu in the test set (eV):', end=' ')
    lo = 1e9; hi = 0
    for nm, (Ha, bl), (Hb, _), nel, ring in CASES:
        for H in (Ha, Hb):
            Ee, mu, w = exact_E(H, None, nel); lo = min(lo, np.abs(w-mu).min()); hi = max(hi, np.abs(w-mu).max())
    print('min |x| = %.3f, max |x| = %.2f' % (lo, hi))
    print('\n== A. error of RELATIVE energies (kcal/mol) from the quadrature alone (messages at the fixed point, so the functional is exact) ==')
    print('   %-34s' % 'nodes' + ' '.join('%22s' % c[0] for c in CASES))
    def row(lab, nw): print('   %-34s' % lab + ' '.join('%22.4f' % e for e in rel_errors(nw)), flush=True)
    for n in (6, 8, 12, 16, 24, 32, 48): row('Gauss-Legendre y=c(t/(1-t))^3, n=%d' % n, gl_nodes(n))
    for n in (6, 8, 12, 16, 24): row('trapezoid in ln y [0.02,400], n=%d' % n, logtrap(n, 0.02, 400.0))
    for (a, b) in ((0.5, 22.0), (0.05, 22.0)):
        for n in (4, 5, 6, 8, 10):
            y, w, e = fitted(n, a, b); row('fitted [%.2f,%.0f] n=%d (max rel %.1e)' % (a, b, n, e), (y, w))
    print('\n== B. same, fitted nodes, with T = 1 and T = 2 sweeps (total error of relative energies incl. truncation) ==')
    for n in (6, 8):
        y, w, e = fitted(n, 0.05, 22.0)
        for T in (0, 1, 2):
            print('   %-34s' % ('fitted n=%d, T=%d' % (n, T)) + ' '.join('%22.4f' % e_ for e_ in rel_errors((y, w), T)))
    print('\n== C. measured primitive costs (numpy batched, single thread), per call on one 4x4 block ==')
    rng = np.random.default_rng(0); nb = 200000
    A = rng.normal(size=(nb, 4, 4)); As = A + A.transpose(0, 2, 1); Ac = A + 1j*rng.normal(size=(nb, 4, 4)); B = rng.normal(size=(nb, 4, 4))
    def tm(f):
        t = time.perf_counter(); f(); return (time.perf_counter()-t)/nb*1e9
    t_eigh = tm(lambda: np.linalg.eigh(As)); t_eigv = tm(lambda: np.linalg.eigvalsh(As)); t_inv = tm(lambda: np.linalg.inv(Ac))
    t_mm = tm(lambda: B @ Ac @ B.transpose(0, 2, 1)); t_det = tm(lambda: np.linalg.slogdet(Ac)); t_eig = tm(lambda: np.linalg.eig(Ac))
    print('   real symmetric 4x4 eigh (with vectors) %.0f ns | eigvalsh %.0f ns | complex inv %.0f ns | sandwich B g B^T %.0f ns | complex slogdet %.0f ns | complex general eig %.0f ns' % (t_eigh, t_eigv, t_inv, t_mm, t_det, t_eig))
    print('   => one message update (sandwich + inverse) = %.2f eigh(4x4);  one closure (general complex eig + 2 products) ~ %.1f eigh(4x4)' % ((t_inv+t_mm)/t_eigh, (t_eig+2*t_mm)/t_eigh))
    print('\n== D. dense diagonalisation vs estimated BZ cost for all-trans polyenes C_nH_n+2 (5 orbitals per CH unit) ==')
    print('   BZ estimate per carbon and node: T sweeps x [~3 C->x 4x4 inverses + ~2 C-C sandwiches] + functional [1 site det + ~1 C-C bond det(1-Pg) incl. product]; H messages are scalars (neglected)')
    per_sweep = 3*t_inv + 2*t_mm; per_fun = 2*t_det + t_mm; per_clo = 3*(t_eig + 2*t_mm)
    for nq, T, clo in ((8, 0, 1), (8, 1, 0), (8, 2, 0), (8, 2, 1), (16, 2, 1)):
        ns = nq*(T*per_sweep + per_fun + clo*per_clo)
        print('   n_freq=%2d T=%d %-12s: %7.1f us per carbon = %5.0f x eigh(4x4)' % (nq, T, 'sqrt closure' if clo else 'free start', ns/1e3, ns/t_eigh))
    ref = 8*(2*per_sweep + per_fun)
    for n in (8, 16, 32, 64, 128, 256):
        N = 5*n+2; H = rng.normal(size=(N, N)); H = H+H.T
        t = time.perf_counter(); np.linalg.eigvalsh(H); t1 = time.perf_counter()-t
        t = time.perf_counter(); np.linalg.eigh(H); t2 = time.perf_counter()-t
        print('   n_C=%4d N_orb=%5d: dense eigvalsh %9.1f us/carbon, eigh (vectors, needed for forces) %9.1f us/carbon | BZ(8 nodes, T=2, free start) est. %.1f us/carbon' % (n, N, t1/n*1e6, t2/n*1e6, ref/1e3))
