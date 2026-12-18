"""Reuse two isolated RKS monomers. Compute total interaction and frozen Coulomb.

Intermolecular coupling of unmodified isolated densities includes the two
electron--nucleus terms, electron repulsion and nuclear repulsion. Reuse the
same dimer density-fitting integrals for J. The calibration checks conventional
four-centre J separately. This is a diagnostic, not a full EDA.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.linalg import block_diag

from generalization.dft import KCAL, scf


def isolated(z, x, config, gpu=False):
    x = np.array(x, float)
    item = {}

    def record(mol, m, dm, result):
        item.update(v=mol.intor_symmetric("int1e_nuc"), nuc=float(mol.energy_nuc()))

    report, density = scf(z, x, config, gpu=gpu, observe=record)
    return dict(item, dm=density, report=report, z=list(z), x=x, config=config)


def check(s, x, config):
    dx = x - s["x"]
    if s["config"] != config or np.max(abs(dx - dx[0])) > 1.0e-10:
        raise ValueError("Only pure translations may reuse a density")
    if s["dm"].shape != s["v"].shape or s["dm"].shape != (s["report"]["nao"],) * 2:
        raise ValueError("Monomer AO count")


def diagnostics(a, b, mol, m, dm, gpu, verify):
    k = len(a["dm"])
    u, v = a["dm"], b["dm"]
    size = k + len(v)
    if (
        size != mol.nao
        or k != mol.aoslice_by_atom()[len(a["z"]) - 1, -1]
        or mol.atom_charges().tolist() != a["z"] + b["z"]
    ):
        raise ValueError("Different basis ordering")

    def dot(x, y):
        return float(np.einsum("ij,ji", x, y))

    h = mol.intor_symmetric("int1e_nuc")
    va = dot(h[:k, :k] - a["v"], u)
    vb = dot(h[k:, k:] - b["v"], v)
    nn = float(mol.energy_nuc()) - a["nuc"] - b["nuc"]
    both = np.zeros((2, size, size))
    both[0, :k, :k] = u
    both[1, k:, k:] = v
    if gpu:
        import cupy as cp

        j = cp.asnumpy(m.with_df.get_jk(cp.asarray(both), with_k=False)[0])
    else:
        j = m.with_df.get_jk(both, with_k=False)[0]
    uv, vu = dot(j[0, k:, k:], v), dot(j[1, :k, :k], u)
    reciprocal = abs(uv - vu) * KCAL
    if reciprocal > 1e-6:
        raise ValueError("Inconsistent Coulomb bilinear form")
    cp_term = (nn + va + vb + 0.5 * (uv + vu)) * KCAL
    delta = dm - both.sum(0)
    mu = -np.einsum("kij,ji->k", mol.intor_symmetric("int1e_r", comp=3), delta) * 2.541746473
    if not np.isfinite(cp_term) or not np.isfinite(mu).all():
        raise ValueError("Invalid density diagnostic")
    data = dict(coulomb=cp_term, reciprocity=reciprocal, response=mu.tolist())
    if verify:
        from pyscf.scf.hf import get_jk

        exact = get_jk(mol, both[0], with_k=False)[0]
        data["exact_coulomb"] = (nn + va + vb + dot(exact[k:, k:], v)) * KCAL
        data["fit_error"] = data["exact_coulomb"] - cp_term
    return data


def evaluate(a, b, x, config, gpu=False, verify=False, guess=True):
    t = time.monotonic()
    n = len(a["z"])
    z = a["z"] + b["z"]
    x = np.asarray(x, float)
    check(a, x[:n], config)
    check(b, x[n:], config)
    first = block_diag(a["dm"], b["dm"]) if guess else None

    def record(mol, m, dm, result):
        result.update(diagnostics(a, b, mol, m, dm, gpu, verify))

    result, _ = scf(z, x, config, gpu=gpu, observe=record, first=first)
    result.update(
        total=(result["energy"] - a["report"]["energy"] - b["report"]["energy"]) * KCAL,
        wall=time.monotonic() - t,
    )
    return result
