"""2. sensitivity of the bound to errors in Lam around the gauge-fixed optimum. Energies kcal/mol (both spins)."""
import numpy as np
from plib import *
rng = np.random.default_rng(2)
def types(q):
    """label every independent pattern entry: atom-s-s, atom-s-p, atom-p-p, H, pair XX ss/sp/pp, pair XH"""
    owner = np.zeros(q.n, int); orb = np.zeros(q.n, int)
    for a, b in enumerate(q.blocks):
        for k, o in enumerate(b): owner[o] = a; orb[o] = k
    lab = []
    for i, j in q.idx:
        a, b = owner[i], owner[j]; hi, hj = q.sp[a] == 'H', q.sp[b] == 'H'; si, sj = orb[i] == 0, orb[j] == 0
        if a == b: lab.append('H' if hi else 'atom ss' if (si and sj) else 'atom sp' if (si or sj) else 'atom pp')
        elif hi or hj: lab.append('pair XH')
        else: lab.append('pair XX ss' if (si and sj) else 'pair XX sp' if (si or sj) else 'pair XX pp')
    return np.array(lab)
def pert(q, kind, eps, lab):
    lv = q.Lam[q.idx[:, 0], q.idx[:, 1]]; z = rng.standard_normal(len(lv))
    if kind == 'rand-elem': d = eps * np.abs(lv) * z
    elif kind == 'rand-rms': d = eps * np.sqrt((lv**2).mean()) * z * 0 + eps * z * np.linalg.norm(q.Lam) / np.sqrt(len(lv) * 2)   # isotropic, |dLam|_F ~ eps |Lam|_F
    elif kind == 'scale+': d = eps * lv
    elif kind == 'scale-': d = -eps * lv
    elif kind == 'pair scale+': d = eps * lv * np.char.startswith(lab, 'pair')
    elif kind == 'pair scale-': d = -eps * lv * np.char.startswith(lab, 'pair')
    elif kind == 'atom scale+': d = eps * lv * ~np.char.startswith(lab, 'pair')
    elif kind.startswith('only '): d = eps * np.abs(lv) * z * (lab == kind[5:])
    return to_mat(d, q.idx, q.n)
def dE(q, Dm):
    g = G_U(q.X, q.Lam + Dm)[0]; return (g - q.G) * KCAL      # >0: bound gets looser (energy too low by this much); inf = not PD
cases = [('ethylene 0', lambda: ethylene(0)), ('ethylene 60', lambda: ethylene(60)), ('butadiene 180', lambda: butadiene(180)), ('butadiene 90', lambda: butadiene(90)),
         ('propene', propene), ('formaldehyde', formaldehyde), ('methanol', methanol)]
EPS = (0.01, 0.03, 0.10, 0.30); NS = 40
for tau in (1e-2, 1e-3, 1e-4):
    print('\n===== gauge tau = %.0e : energy error (kcal/mol, mean over %d draws [max]; "nPD" = fraction of draws where Lam is no longer positive definite, bound undefined)' % (tau, NS))
    Q = {n: Sys(*f(), tau=tau) for n, f in cases}
    for kind in ('rand-elem', 'rand-rms', 'scale+', 'scale-', 'pair scale+', 'pair scale-', 'atom scale+'):
        print(' perturbation: %s' % kind)
        for n, q in Q.items():
            lab = types(q); out = []
            for eps in EPS:
                v = np.array([dE(q, pert(q, kind, eps, lab)) for _ in range(NS if 'rand' in kind else 1)]); ok = np.isfinite(v)
                out.append('%7.3f [%7.3f] nPD %.2f' % (v[ok].mean() if ok.any() else np.nan, v[ok].max() if ok.any() else np.nan, 1 - ok.mean()) if 'rand' in kind else '%8.4f' % v[0])
            print('   %-14s eps=1,3,10,30%%:  %s' % (n, ' | '.join(out)))
    print(' which components matter (rand-elem restricted to one type, eps = 3%; expectation from Hessian diag = 1/2 eps^2 sum H_kk Lam_k^2):')
    for n, q in Q.items():
        lab = types(q); lv = q.Lam[q.idx[:, 0], q.idx[:, 1]]; F, g, Hs, G = grad_hess(q.X, q.Lam, q.idx, tau=0.0); hd = np.diag(Hs); out = []
        for t in ('atom ss', 'atom sp', 'atom pp', 'H', 'pair XX ss', 'pair XX sp', 'pair XX pp', 'pair XH'):
            m = lab == t
            if m.any(): out.append('%s %.3f' % (t, 0.5 * 0.03**2 * (hd[m] * lv[m]**2).sum() * KCAL))
        w = np.linalg.eigvalsh(Hs)
        print('   %-14s %s | Hess(G) eig: min %.1e median %.1e max %.1e; #eig < 1e-3: %d of %d' % (n, '; '.join(out), w[0], np.median(w), w[-1], (w < 1e-3).sum(), len(w)))
    print(' barrier errors with INDEPENDENT rand-elem errors at the two end points (kcal/mol, rms over %d draws); exact barriers: ' % NS, end='')
    prs = (('ethylene 0', 'ethylene 60'), ('butadiene 180', 'butadiene 90'))
    print('; '.join('%s->%s %.2f' % (a, b, (Q[b].Eex - Q[a].Eex) * KCAL) for a, b in prs))
    for a, b in prs:
        out = []
        for eps in EPS:
            la, lb = types(Q[a]), types(Q[b]); v = np.array([dE(Q[a], pert(Q[a], 'rand-elem', eps, la)) - dE(Q[b], pert(Q[b], 'rand-elem', eps, lb)) for _ in range(NS)]); ok = np.isfinite(v)
            out.append('%7.3f (nPD %.2f)' % (np.sqrt((v[ok]**2).mean()) if ok.any() else np.nan, 1 - ok.mean()))
        print('   %s -> %s  eps=1,3,10,30%%: %s' % (a, b, ' | '.join(out)))
    print(' barrier errors with the SAME relative error pattern at both end points (scale+ / pair scale+ / pair scale-), kcal/mol:')
    for a, b in prs:
        la, lb = types(Q[a]), types(Q[b])
        print('   %s -> %s  ' % (a, b) + ' ; '.join('%s: ' % k + ' '.join('%+.3f' % (dE(Q[a], pert(Q[a], k, e, la)) - dE(Q[b], pert(Q[b], k, e, lb))) for e in EPS) for k in ('scale+', 'pair scale+', 'pair scale-')))
