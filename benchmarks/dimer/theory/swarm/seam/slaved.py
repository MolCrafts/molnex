"""Falsification test on QM monomers (analysis only, RHF/6-31G*, Hirshfeld atoms, same recipe as
../../penetration.py): is the ANISOTROPIC part of the penetration potential slaved to the atom's own
multipoles, as the seam predicts?

Seam prediction (one-centre s+p density matrix):  chi_lm(r) = X_l^{element}(r) * Q_lm  for l = 1, 2,
with ONE radial function per element and l, and no l = 3, 4 invisible part.
Measured: chi_lm(r) = angular projection of [exact atomic potential - point multipoles (l <= 4)].
"""
import sys
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf
from scipy import special

BOHR = 0.529177210903
ROOT = Path("/mdata/lijichen/physics-mlip/lab/projects/configurable-mlip/work/scaling-5090/data")
SYM = {1: "H", 6: "C", 8: "O"}
ROLE = {4: ["C(H2CO)", "O(H2CO)", "H(H2CO)", "H(H2CO)"], 6: ["C(MeOH)", "O(MeOH)", "H(methyl)", "H(methyl)", "H(methyl)", "H(hydroxyl)"]}
RAD = np.array([1.1, 1.4, 1.7, 2.0, 2.3]) / BOHR
LMAX = 4


def ylm(l, m, theta, phi):
    return special.sph_harm_y(l, m, theta, phi) if hasattr(special, "sph_harm_y") else special.sph_harm(m, l, phi, theta)


def shell():
    c, w = np.polynomial.legendre.leggauss(10)
    phi = np.arange(20) * 2 * np.pi / 20
    ct, ph = np.meshgrid(c, phi, indexing="ij")
    st = np.sqrt(1 - ct**2)
    return np.stack([st * np.cos(ph), st * np.sin(ph), ct], -1).reshape(-1, 3), np.repeat(w, 20) * (2 * np.pi / 20)


def angles(v):
    r = np.linalg.norm(v, axis=-1)
    return r, np.arccos(np.clip(v[..., 2] / r, -1, 1)), np.arctan2(v[..., 1], v[..., 0])


def atoms_of(z, x):
    mol = gto.M(atom=[(SYM[int(a)], tuple(p)) for a, p in zip(z, x)], basis="6-31g*", unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-10)
    grid = dft.gen_grid.Grids(mol)
    grid.level = 4
    grid.build()
    ao = dft.numint.eval_ao(mol, grid.coords)
    rho = np.einsum("gi,ij,gj->g", ao, mf.make_rdm1(), ao)
    free = scf.hf.init_guess_by_atom(mol)
    sl = mol.aoslice_by_atom()
    pro = np.stack([np.einsum("gi,ij,gj->g", ao[:, a:b], free[a:b, a:b], ao[:, a:b]) for a, b in sl[:, 2:]])
    part = pro / pro.sum(0).clip(1e-300) * rho
    dirs, wd = shell()
    _, tp, pp = angles(dirs)
    R = mol.atom_coords()
    out = []
    for i in range(mol.natm):
        d = grid.coords - R[i]
        r, th, ph = angles(d)
        rw = part[i] * grid.weights
        P = R[i] + RAD[:, None, None] * dirs[None]
        exact = np.stack([mol.atom_charge(i) / rr - (rw[None] / np.linalg.norm(p[:, None] - grid.coords[None], axis=-1)).sum(-1) for rr, p in zip(RAD, P)])
        Q, mult = {}, np.zeros(exact.shape, complex)
        for l in range(LMAX + 1):
            for m in range(-l, l + 1):
                q = -(rw * r**l * np.conj(ylm(l, m, th, ph))).sum() + (mol.atom_charge(i) * np.conj(ylm(0, 0, 0.0, 0.0)) if l == 0 else 0.0)
                Q[l, m] = q
                mult += 4 * np.pi / (2 * l + 1) * q * ylm(l, m, tp, pp)[None] / RAD[:, None] ** (l + 1)
        chi = exact - mult.real
        proj = {(l, m): (chi * np.conj(ylm(l, m, tp, pp))[None] * wd[None]).sum(-1) for l in range(LMAX + 1) for m in range(-l, l + 1)}
        geo = {}
        for l in (1, 2):
            for c, heavy in (("H", False), ("heavy", True)):
                acc = np.zeros(2 * l + 1, complex)
                for j in range(mol.natm):
                    v = R[j] - R[i]
                    if j != i and np.linalg.norm(v) * BOHR < 1.7 and (mol.atom_charge(j) > 1) == heavy:
                        _, tj, pj = angles(v)
                        acc += np.array([np.conj(ylm(l, m, tj, pj)) for m in range(-l, l + 1)])
                geo[l, c] = acc
        out.append((Q, proj, (chi**2 * wd).sum(-1), geo))
    return out


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rows = {}
    for system, cut in ((1, 4), (5, 6)):
        d = np.load(ROOT / f"train-{system}.npz")
        keep = np.arange(len(d["strong"]))[:: max(1, len(d["strong"]) // frames)][:frames]
        for k in keep:
            for lo, hi in ((0, cut), (cut, len(d["z"]))):
                z, x = d["z"][lo:hi], d["x"][k, lo:hi]
                for role, a in zip(ROLE[len(z)], atoms_of(z, x)):
                    rows.setdefault(role, []).append(a)
                print("done", system, int(k), lo, flush=True)
    kcal = 627.5095
    print("radii (A):", np.round(RAD * BOHR, 2))
    print("\nA. share of the penetration power <chi^2> on each shell carried by angular channel l (l<=4 multipoles removed)")
    for role, items in rows.items():
        tot = np.mean([a[2] for a in items], 0)
        line = []
        for l in range(LMAX + 1):
            pw = np.mean([sum(np.abs(a[1][l, m]) ** 2 for m in range(-l, l + 1)) for a in items], 0)
            line.append("l=%d " % l + " ".join("%.2f" % v for v in pw / tot))
        print(f"  {role:12s} n={len(items):2d}  rms(kcal/mol/e) " + " ".join("%.2f" % v for v in np.sqrt(tot / (4 * np.pi)) * kcal))
        print("      " + " | ".join(line))
    print("\nB. slaving test: chi_lm(r) = X_l(r) Q_lm with one real X_l(r) per chemical role; R^2 over atoms, conformers, m")
    print("   (R^2 = 1: the anisotropic invisible mode is fixed by the atom's own multipole; cos = mean alignment)")
    groups = dict(rows)
    groups["all C"] = rows["C(H2CO)"] + rows["C(MeOH)"]
    groups["all O"] = rows["O(H2CO)"] + rows["O(MeOH)"]
    groups["all H"] = rows["H(H2CO)"] + rows["H(methyl)"] + rows["H(hydroxyl)"]
    for role, items in groups.items():
        for l in (1, 2):
            Qv = np.array([[a[0][l, m] for m in range(-l, l + 1)] for a in items])  # (n, 2l+1)
            r2, cs, Xs = [], [], []
            for ir in range(len(RAD)):
                Cv = np.array([[a[1][l, m][ir] for m in range(-l, l + 1)] for a in items])
                X = np.real(np.vdot(Qv, Cv)) / np.real(np.vdot(Qv, Qv))
                r2.append(1 - np.sum(np.abs(Cv - X * Qv) ** 2) / np.sum(np.abs(Cv) ** 2))
                cs.append(np.mean([np.real(np.vdot(q, c)) / (np.linalg.norm(q) * np.linalg.norm(c) + 1e-300) for q, c in zip(Qv, Cv)]))
                Xs.append(X)
            print(f"  {role:12s} l={l}  R^2 " + " ".join("%6.3f" % v for v in r2) + "   cos " + " ".join("%5.2f" % v for v in cs) + "   X_l " + " ".join("%+.3e" % v for v in Xs) + f"   <|Q|> {np.mean(np.linalg.norm(Qv, axis=1)):.3f}")
    print("\nD. bond-directed invisible modes: chi_lm(r) = X Q_lm + sum_c Y_c sum_{bonded j in class c} Y*_lm(R_ij), real coefficients,")
    print("   pooled over all roles of an element. R^2 for regressors: [Q only] / [bond directions only] / [Q + bond directions]")
    for role in ("all C", "all O", "all H"):
        items = groups[role]
        for l in (1, 2):
            Qv = np.array([[a[0][l, m] for m in range(-l, l + 1)] for a in items])
            gH = np.array([a[3][l, "H"] for a in items])
            gX = np.array([a[3][l, "heavy"] for a in items])
            line = []
            for ir in range(len(RAD)):
                Cv = np.array([[a[1][l, m][ir] for m in range(-l, l + 1)] for a in items])
                y = np.concatenate([Cv.real.ravel(), Cv.imag.ravel()])
                r2 = []
                for regs in ((Qv,), (gH, gX), (Qv, gH, gX)):
                    A = np.stack([np.concatenate([g.real.ravel(), g.imag.ravel()]) for g in regs], 1)
                    A = A[:, np.abs(A).sum(0) > 1e-12]
                    res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
                    r2.append(1 - (res**2).sum() / (y**2).sum())
                line.append("%.2f/%.2f/%.2f" % tuple(r2))
            print(f"  {role:6s} l={l}  " + "   ".join(line))
    print("\nC. isotropic channel: chi_00(r) = A(r) + B(r) q over atoms of one element (charge-slaved breathing); R^2")
    for role in ("all C", "all O", "all H"):
        items = groups[role]
        q = np.array([np.real(a[0][0, 0]) * np.sqrt(4 * np.pi) for a in items])
        r2 = []
        for ir in range(len(RAD)):
            c = np.array([np.real(a[1][0, 0][ir]) for a in items])
            A = np.stack([np.ones_like(q), q], 1)
            res = c - A @ np.linalg.lstsq(A, c, rcond=None)[0]
            r2.append(1 - res.var() / c.var())
        print(f"  {role:8s} charge range {q.min():+.3f}..{q.max():+.3f}   R^2 " + " ".join("%6.3f" % v for v in r2))


main()
