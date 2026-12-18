"""Contract only occupied monomer blocks against the full joint auxiliary basis."""

from __future__ import annotations

import argparse
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import df, lib
from scipy.linalg import cho_factor, cho_solve

from generalization import dft
from medium_coulomb import basis
from rigid_force.references import digest, write


def projection(mol, dm, aux):
    # Each AO product is symmetric. The off-diagonal triangular entries carry
    # both ordered contributions to the real closed-shell density.
    packed = lib.pack_tril(dm + dm.T - np.diag(dm.diagonal()))
    p = df.incore.aux_e2(mol, aux, aosym="s2ij")
    if p.shape != (len(packed), aux.nao):
        raise ValueError("Unexpected auxiliary index order")
    v = packed @ p
    if not np.isfinite(v).all():
        raise ValueError("Invalid density projection")
    return v


def auxiliary(mol):
    return df.addons.make_auxmol(mol, dft.method()["fit"])


def own(site):
    m = basis.molecule(site["z"], site["x"])
    return projection(m, site["dm"], auxiliary(m))


def solve(v, l, r):
    if v.shape != (len(l), len(l)) or l.shape != r.shape or not np.isfinite(v).all():
        raise ValueError("Unexpected Coulomb metric")
    density = np.column_stack([l, r])
    f = cho_factor(v, lower=True, check_finite=False)
    solution = cho_solve(f, density, check_finite=False)
    defect = float(np.max(abs(v @ solution - density)))
    uv, vu = l @ solution[:, 1], r @ solution[:, 0]
    delta = float(abs(uv - vu) * dft.KCAL)
    if not (delta < 1.0e-6 and defect < 1.0e-8 and min(uv, vu) > 0):
        raise ValueError(("Asymmetric J or inaccurate metric solve", defect, delta))
    return float(0.5 * (uv + vu)), delta, defect


def compute(a, b, mol, self_a, self_b):
    k, n = len(a["dm"]), len(a["z"])
    x = mol.atom_coords(unit="Angstrom")
    ma = basis.molecule(a["z"], x[:n])
    mb = basis.molecule(b["z"], x[n:])
    aux = auxiliary(mol)
    aa, bb = auxiliary(ma), auxiliary(mb)
    if aux.nao != aa.nao + bb.nao or aux.aoslice_by_atom()[n - 1, -1] != aa.nao:
        raise ValueError("Fragment and dimer fitting bases differ")
    start = perf_counter()
    left = np.concatenate((self_a, projection(ma, a["dm"], bb)))
    right = np.concatenate((projection(mb, b["dm"], aa), self_b))
    projected = perf_counter()
    ee, re, err = solve(aux.intor("int2c2e", hermi=1), left, right)
    metric = perf_counter()
    h = mol.intor_symmetric("int1e_nuc")
    va = float(np.einsum("ij,ji", h[:k, :k] - a["v"], a["dm"]))
    vb = float(np.einsum("ij,ji", h[k:, k:] - b["v"], b["dm"]))
    nn = float(mol.energy_nuc()) - a["nuc"] - b["nuc"]
    terms = [nn, va, vb, ee]
    if not (nn > 0 and va < 0 and vb < 0 and np.isfinite(terms).all()):
        raise ValueError("Invalid cross terms")
    return dict(
        coulomb=sum(terms) * dft.KCAL,
        terms=terms,
        reciprocity=re,
        residual=err,
        projected=projected - start,
        metric=metric - projected,
        one_electron=perf_counter() - metric,
    )


def run(root, parent, index):
    roster = basis.Roster(root, parent, "fit")
    i, j = roster.probes()[index]
    a, b, mol = roster.frame(i, j)
    start = perf_counter()
    left, right = own(a), own(b)
    t = perf_counter()
    result = compute(a, b, mol, left, right)
    seconds = perf_counter() - t
    record = dict(
        spec=basis.SPEC,
        source=basis.ISOLATED,
        program=digest(Path(__file__)),
        basis=digest(Path(basis.__file__)),
        i=i,
        j=j,
        index=index,
        versions=roster.versions,
        nao=mol.nao,
        own=t - start,
        seconds=seconds,
        result=result,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(record["seconds"], record["own"], record["rss_kib"], result, flush=True)
    print(write(root / "pilot" / f"project-{index}.json", record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("index", type=int, choices=range(6))
    run(**vars(p.parse_args()))
