"""Fragment force on the right under rigid translation of a frozen density."""

from __future__ import annotations

import numpy as np
from pyscf import df, gto, lib
from pyscf.data.nist import BOHR
from scipy.linalg import cho_factor, cho_solve

from generalization.dft import KCAL
from medium_coulomb import basis, project
from medium_coulomb.approval import require

FACTOR = KCAL / BOHR


def solve(v, left, right):
    both = np.column_stack((left, right))
    xy = cho_solve(cho_factor(v, lower=True), both)
    residual = float(np.max(abs(v @ xy - both)))
    ab, ba = float(left @ xy[:, 1]), float(right @ xy[:, 0])
    reciprocity = abs(ab - ba) * KCAL
    require(min(ab, ba) > 0 and reciprocity < 1e-6 and residual < 1e-8, "Bad Coulomb metric solve")
    return xy, (ab + ba) / 2, reciprocity, residual


def aux_gradient(mol, dm, aux):
    """Contract with the electronic gradient on the *other* auxiliary basis."""
    packed = lib.pack_tril(dm + dm.T - np.diag(dm.diagonal()))
    loc = aux.ao_loc_nr()
    cap = max(1, (160 * 1024**2) // (3 * 8 * len(packed)))
    result = np.empty((3, aux.nao))
    start = 0
    while start < aux.nbas:
        end = max(start + 1, int(np.searchsorted(loc, loc[start] + cap, side="right") - 1))
        sl = slice(loc[start], loc[end])
        p = df.incore.aux_e2(
            mol,
            aux,
            intor="int3c2e_ip2",
            aosym="s2ij",
            comp=3,
            shls_slice=(0, mol.nbas, 0, mol.nbas, start, end),
        )
        require(p.shape == (3, len(packed), sl.stop - sl.start), "Wrong AO derivative layout")
        for k in range(3):
            result[k, sl] = packed @ p[k]
        del p
        start = end
    return result


def nuclear(mol, dm, other):
    """Electron–nuclear energy and force on translating the other nuclei, in a.u."""
    value = 0.0
    f = np.zeros(3)
    for z, r in zip(other.atom_charges(), other.atom_coords(), strict=True):
        with mol.with_rinv_origin(r):
            value -= z * np.einsum("ij,ji", dm, mol.intor_symmetric("int1e_rinv"))
            ip = mol.intor("int1e_iprinv", comp=3)
            f += (2 * z) * np.einsum("kij,ji->k", ip, dm)
    return float(value), f


def electron_force(aa, bb, g_ab, g_ba, xy):
    """d(x^T V y) under right translation at fixed x,y, minus both projection slopes."""
    xa, ya = xy[: aa.nao].T
    xb, yb = xy[aa.nao :].T
    grad = gto.intor_cross("int2c2e_ip1", aa, bb, comp=3)
    metric = np.array([xa @ (g @ yb) + ya @ (g @ xb) for g in grad])
    projection = g_ab @ yb - g_ba @ xa
    return projection, metric


def evaluate(a, b, mol, left, right):
    n = len(a["z"])
    x = mol.atom_coords(unit="Angstrom")
    ma, mb = basis.molecule(a["z"], x[:n]), basis.molecule(b["z"], x[n:])
    aa, bb = project.auxiliary(ma), project.auxiliary(mb)
    aux = project.auxiliary(mol)
    require(
        aa.nao + bb.nao == aux.nao and aux.aoslice_by_atom()[n - 1, -1] == aa.nao,
        "Wrong auxiliary order",
    )
    require(left.shape == (aa.nao,) and right.shape == (bb.nao,), "Wrong self projection")
    lvec = np.concatenate([left, project.projection(ma, a["dm"], bb)])
    rvec = np.concatenate([project.projection(mb, b["dm"], aa), right])
    v = aux.intor("int2c2e", hermi=1)
    xy, ee, reciprocity, residual = solve(v, lvec, rvec)
    del v
    g_ab = aux_gradient(ma, a["dm"], bb)
    g_ba = aux_gradient(mb, b["dm"], aa)
    fp, fm = electron_force(aa, bb, g_ab, g_ba, xy)
    va, fa = nuclear(ma, a["dm"], mb)
    vb, fb = nuclear(mb, b["dm"], ma)
    dx = mb.atom_coords()[None, :, :] - ma.atom_coords()[:, None, :]
    r = np.linalg.norm(dx, axis=-1)
    zz = np.outer(ma.atom_charges(), mb.atom_charges())
    nn = float((zz / r).sum())
    fn = np.einsum("ijk,ij->k", dx, zz / r**3)
    terms = np.asarray([nn, va, vb, ee]) * KCAL
    forces = np.asarray([fn, fa, -fb, fp + fm]) * FACTOR
    require(
        nn > 0 and va < 0 and vb < 0 and np.isfinite(terms).all() and np.isfinite(forces).all(),
        "Invalid Coulomb terms",
    )
    return dict(
        terms=terms.tolist(),
        forces=forces.tolist(),
        projection=(fp * FACTOR).tolist(),
        metric=(fm * FACTOR).tolist(),
        energy=float(terms.sum()),
        force=forces.sum(0).tolist(),
        reciprocity=reciprocity,
        residual=residual,
    )
