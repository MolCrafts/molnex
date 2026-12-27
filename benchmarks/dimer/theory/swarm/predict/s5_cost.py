"""5. cost of evaluating G(Lam) once, WITHOUT iterating on Lam.
Atom-only Lam: closed form (one 4x4 eig per atom + two rotations per bond).
Atom + bonded-pair Lam: Lam is not block diagonal, so U (Lam U + U Lam = 2X) needs a linear solve. Measured here:
preconditioned CG on the Lyapunov operator (preconditioner = closed-form atom-block solve), iterations to reach a given
energy accuracy, the spatial range of U, and multiplication counts per atom per iteration."""
import numpy as np
from plib import *
from s3_local import gdist
EIG4 = 9 * 4**3      # ~flops of a symmetric 4x4 eigendecomposition with vectors (9 n^3 rule of thumb)
def atom_solver(q, Ld):
    ev = [np.linalg.eigh(q.blk(Ld, i, i)) for i in range(len(q.sp))]; V = np.zeros((q.n, q.n)); l = np.zeros(q.n)
    for b, (w, v) in zip(q.blocks, ev): V[np.ix_(b, b)] = v; l[b] = w
    return lambda Rm: V @ ((V.T @ Rm @ V) / (l[:, None] + l[None, :])) @ V.T
def pcg(q, Lam, tols, maxit=2000, Dh=None):
    """solve Lam U + U Lam = 2X. Returns iterations needed for |G_k - G| < tol (kcal/mol) for each tol."""
    X = q.X; Gex = G_U(X, Lam)[0]; Ld = Lam * mask_of(q.blocks, q.bonds, q.n, pair=False); Minv = atom_solver(q, Ld)
    op = lambda U: Lam @ U + U @ Lam; U = Minv(2 * X); r = 2 * X - op(U); z = Minv(r); p = z.copy(); rz = (r * z).sum(); need = {}; hist = []
    for it in range(maxit + 1):
        Gk = 0.5 * np.trace(Lam) + (U * X).sum() - 0.5 * (Lam * (U @ U)).sum(); err = abs(Gk - Gex) * KCAL; hist.append(err)
        for t in tols:
            if t not in need and err < t and all(h < t for h in hist[-1:]): need[t] = it
        if len(need) == len(tols): break
        Ap = op(p); a = rz / (p * Ap).sum(); U = U + a * p; r = r - a * Ap; z = Minv(r); rz2 = (r * z).sum(); p = z + rz2 / rz * p; rz = rz2
    return [need.get(t, -1) for t in tols], hist[0]
def mults(q, r):
    """scalar multiplications per atom for one product Lam*U with U kept on atom pairs within r bonds (block sparse)."""
    nat = len(q.sp); D = np.array([gdist(nat, q.bonds, [i]) for i in range(nat)]); m = np.array([len(b) for b in q.blocks]); tot = 0; ublocks = 0
    nbr = [[i] + [b if a == i else a for a, b in q.bonds if i in (a, b)] for i in range(nat)]
    for i in range(nat):
        for j in range(nat):
            if D[i, j] > r: continue
            ublocks += 2 * (m[i]**2 * m[j] + m[i] * m[j]**2)        # preconditioner: two rotations in, two out
            for k in nbr[i]:
                if D[k, j] <= r: tot += m[i] * m[k] * m[j]
    return tot / nat, ublocks / nat, (D <= r).sum() / nat
print('assumed cost of one symmetric 4x4 eigendecomposition: %d flops' % EIG4)
for name, g in (('alkane C10H22', alkane(10)), ('polyene C10H12', polyene(10))):
    for tau in (1e-1, 1e-2, 1e-3):
        q = Sys(*g, tau=tau); nat = len(q.sp); nh = sum(s != 'H' for s in q.sp); le = np.linalg.eigvalsh(q.Lam)
        G, U = G_U(q.X, q.Lam); D = np.array([gdist(nat, q.bonds, [i]) for i in range(nat)])
        dec = [max(np.abs(q.blk(U, i, j)).max() for i in range(nat) for j in range(nat) if D[i, j] == r) for r in range(0, 8)]
        tr = []
        for r in (1, 2, 3, 4, 6):
            Ut = U.copy()
            for i in range(nat):
                for j in range(nat):
                    if D[i, j] > r: Ut[np.ix_(q.blocks[i], q.blocks[j])] = 0
            Gt = 0.5 * np.trace(q.Lam) + (Ut * q.X).sum() - 0.5 * (q.Lam * (Ut @ Ut)).sum(); tr.append('r=%d: %.2f' % (r, (Gt - G) * KCAL))
        its, e0 = pcg(q, q.Lam, (1.0, 0.1, 0.01))
        print('\n%s (n=%d, %d atoms, %d heavy)  tau=%.0e  E-Eex %.3f eV  cond(Lam) %.0f' % (name, q.n, nat, nh, tau, q.E - q.Eex, le[-1] / le[0]))
        print('   max |U| block element vs bond distance 0..7: ' + ' '.join('%.1e' % d for d in dec))
        print('   G error (kcal/mol) if the converged U is truncated to r bonds (no longer a bound): ' + '  '.join(tr))
        print('   PCG on the Lyapunov equation: error of the zeroth (atom-block closed-form) solve %.1f kcal/mol; iterations to 1 / 0.1 / 0.01 kcal/mol: %s' % (e0, its))
        for r in (2, 3, 4, 99):
            mu_, pc, nb = mults(q, r); per = 2 * 2 * mu_ + 2 * pc + 6 * nb * 8      # (Lam U + U Lam): mult+add; preconditioner rotations; axpys/dots (rough)
            print('   U range r=%-3s: %.0f atom-neighbours in U per atom; ~%.0f flops per atom per iteration = %.0f x eig4;  total to 0.1 kcal/mol (%d its): %.0f x eig4 per atom  [heavy atom only: x%.1f]'
                  % ('all' if r == 99 else r, nb, per, per / EIG4, its[1], per * (its[1] + 1) / EIG4, nat / nh))
        print('   reference: dense eigh of H for this molecule: 9 n^3 / atoms = %.0f flops per atom = %.0f x eig4' % (9 * q.n**3 / nat, 9 * q.n**3 / nat / EIG4))
q = Sys(*alkane(10), pair=False, tau=1e-5); nat = len(q.sp); m = np.array([len(b) for b in q.blocks])
bond = sum(2 * 2 * (m[i]**2 * m[j] + m[i] * m[j]**2) + 3 * m[i] * m[j] for i, j in q.bonds); eig = sum(EIG4 if k == 4 else 1 for k in m)
print('\natom-only Lam (star level, block diagonal): closed form. alkane C10H22: eig %.0f + bond rotations %.0f = %.0f flops per atom = %.2f x eig4 per atom (%.2f x eig4 per heavy atom)' % (eig / nat, bond / nat, (eig + bond) / nat, (eig + bond) / nat / EIG4, (eig + bond) / 10 / EIG4))
