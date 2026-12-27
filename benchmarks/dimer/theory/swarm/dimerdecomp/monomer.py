"""Monomer-only quantities (everything a 'derived' model is allowed to use).

Hirshfeld atoms (free-atom RHF/6-31G* promolecule, same convention as ../../penetration.py):
complex multipoles q_lm (l<=LMAX) about each nucleus, Cartesian charge/dipole/traceless quadrupole,
distributed charge-flow + dipole polarizabilities from coupled-perturbed HF with the Hirshfeld weight
functions as local operators, molecular polarizability, exact electrostatic potential at points.
"""
import numpy as np
from pyscf import ao2mo, dft, scf
from scipy import special

LMAX = 6


def ylm(l, m, theta, phi):
    if hasattr(special, "sph_harm_y"):
        return special.sph_harm_y(l, m, theta, phi)
    return special.sph_harm(m, l, phi, theta)


def angles(v):
    r = np.linalg.norm(v, axis=-1)
    return r, np.arccos(np.clip(v[..., 2] / np.maximum(r, 1e-300), -1, 1)), np.arctan2(v[..., 1], v[..., 0])


def sphere(n=24):
    """Product quadrature on the unit sphere, exact for polynomials of degree 2n-1."""
    c, w = np.polynomial.legendre.leggauss(n)
    phi = np.arange(2 * n) * np.pi / n
    ct, ph = np.meshgrid(c, phi, indexing="ij")
    st = np.sqrt(1 - ct**2)
    return np.stack([st * np.cos(ph), st * np.sin(ph), ct], -1).reshape(-1, 3), np.repeat(w, 2 * n) * (np.pi / n)


def analyse(mol, mo_coeff, mo_energy, polar=True, level=3):
    nocc = mol.nelectron // 2
    Co, Cv = mo_coeff[:, :nocc], mo_coeff[:, nocc:]
    D = 2 * Co @ Co.T
    grid = dft.gen_grid.Grids(mol); grid.level = level; grid.build()
    ao = dft.numint.eval_ao(mol, grid.coords)
    rho = np.einsum("gi,ij,gj->g", ao, D, ao)
    free = scf.hf.init_guess_by_atom(mol)
    sl = mol.aoslice_by_atom()
    pro = np.stack([np.einsum("gi,ij,gj->g", ao[:, a:b], free[a:b, a:b], ao[:, a:b]) for a, b in sl[:, 2:]])
    w = pro / pro.sum(0).clip(1e-300)
    R = mol.atom_coords()
    Z = mol.atom_charges().astype(float)
    n = mol.natm
    qlm = np.zeros((n, (LMAX + 1) ** 2), complex)
    q = np.zeros(n); mu = np.zeros((n, 3)); th = np.zeros((n, 3, 3)); r2 = np.zeros(n)
    ops = []
    for i in range(n):
        d = grid.coords - R[i]
        r, t, p = angles(d)
        rw = w[i] * rho * grid.weights
        k = 0
        for l in range(LMAX + 1):
            for m in range(-l, l + 1):
                qlm[i, k] = -(rw * r**l * np.conj(ylm(l, m, t, p))).sum()
                k += 1
        qlm[i, 0] += Z[i] / np.sqrt(4 * np.pi)
        q[i] = Z[i] - rw.sum()
        mu[i] = -(rw[:, None] * d).sum(0)
        M = -np.einsum("g,ga,gb->ab", rw, d, d)
        r2[i] = -np.trace(M)  # electron <r^2> of the atom (positive)
        th[i] = 0.5 * (3 * M - np.trace(M) * np.eye(3))
        if polar:
            for f in (np.ones(len(d)), d[:, 0], d[:, 1], d[:, 2]):
                ops.append(Co.T @ np.einsum("gi,g,gj->ij", ao, w[i] * f * grid.weights, ao) @ Cv)
    out = dict(qlm=qlm, q=q, mu=mu, theta=th, r2=r2, R=R, Z=Z)
    if polar:
        nv = Cv.shape[1]
        eo, ev = mo_energy[:nocc], mo_energy[nocc:]
        eri = ao2mo.restore(1, ao2mo.kernel(mol, mo_coeff), mol.nao)
        o, v = slice(0, nocc), slice(nocc, None)
        H = 4 * eri[o, v, o, v] - eri[o, v, o, v].transpose(0, 3, 2, 1) - eri[o, o, v, v].transpose(0, 2, 1, 3)
        H = H.reshape(nocc * nv, nocc * nv) + np.diag((ev[None] - eo[:, None]).ravel())
        P = np.stack([x.ravel() for x in ops])  # (4n, ov)
        alpha = 4 * P @ np.linalg.solve(H, P.T)  # distributed polarizability, sites x (charge, x, y, z)
        H0 = np.diag((ev[None] - eo[:, None]).ravel())
        dip = np.stack([(Co.T @ m @ Cv).ravel() for m in mol.intor("int1e_r")])
        out.update(alpha=alpha, alpha_mol=4 * dip @ np.linalg.solve(H, dip.T), alpha_mol_unc=4 * dip @ np.linalg.solve(H0, dip.T))
    return out


def mult_potential(mp, pts, L, atoms=None):
    """Potential at pts of the point multipoles (l<=L) of all atoms (or a subset)."""
    out = np.zeros(len(pts))
    for i in (range(len(mp["R"])) if atoms is None else atoms):
        r, t, p = angles(pts - mp["R"][i])
        k = 0
        acc = np.zeros(len(pts), complex)
        for l in range(L + 1):
            for m in range(-l, l + 1):
                acc += 4 * np.pi / (2 * l + 1) * mp["qlm"][i, k] * ylm(l, m, t, p) / r ** (l + 1)
                k += 1
        out += acc.real
    return out


def exact_potential(mol, D, pts):
    """Electrostatic potential of nuclei + electron density D at pts (bohr)."""
    out = np.zeros(len(pts))
    R, Z = mol.atom_coords(), mol.atom_charges()
    for a in range(0, len(pts), 400):
        p = pts[a:a + 400]
        v = mol.intor("int1e_grids", grids=p)
        out[a:a + 400] = (Z[None] / np.linalg.norm(p[:, None] - R[None], axis=-1)).sum(1) - np.einsum("gij,ji->g", v, D)
    return out


_SPH = sphere(24)


def mult_energy(mpA, mpB, L, s=0.25):
    """Interaction energy of the point multipoles (l<=L on both sides). The regular-harmonic expansion
    coefficients of B's (harmonic) multipole potential about each site of A are obtained by quadrature on a
    small sphere; exact for the truncated series, no multipole-interaction tensors needed."""
    dirs, wd = _SPH
    _, t, p = angles(dirs)
    e = 0.0
    for i in range(len(mpA["R"])):
        phi = mult_potential(mpB, mpA["R"][i] + s * dirs, L)
        k = 0
        for l in range(L + 1):
            for m in range(-l, l + 1):
                a = (phi * np.conj(ylm(l, m, t, p)) * wd).sum() / s**l
                e += (a * np.conj(mpA["qlm"][i, k])).real
                k += 1
    return e
