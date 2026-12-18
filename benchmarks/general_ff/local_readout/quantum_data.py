"""Independent water monomer moments and the Hessian for eight frozen source potentials."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import molpy as mp
import numpy as np
from pyscf import lib
from pyscf.data.nist import BOHR

from field_response import common as c
from field_response import quantum
from field_response.common import require
from local_readout import design as k
from water_fields import external as ex
from water_fields import setup as s


def header():
    require(
        c.digest(ex.__file__) == k.EXTERNAL
        and c.digest(s.__file__) == k.PROGRAM
        and c.digest(quantum.__file__) == k.QM
        and lib.num_threads() == 1,
        "Different response program",
    )
    return dict(
        inputs=k.native_stamp(),
        source=c.digest(__file__),
        engine=quantum.header(k.GEOMETRY),
        external=k.EXTERNAL,
        reference=k.QM,
        conversion=s.KCAL,
    )


def moments(mf):
    mol = mf.mol
    dm = mf.make_rdm1()
    center = mol.atom_coords()[0]
    x = mp.op.transform_points(mol.atom_coords(), np.eye(3), -center) * BOHR
    z = mol.atom_charges()
    with mol.with_common_orig(center):
        first = mol.intor("int1e_r", comp=3) * BOHR
        n = len(dm)
        second = mol.intor("int1e_rr", comp=9).reshape(3, 3, n, n) * BOHR**2
    mu = z @ x - np.einsum("aij,ji->a", first, dm)
    m = np.einsum("i,ij,ik->jk", z, x, x) - np.einsum("abij,ji->ab", second, dm)
    theta = 0.5 * (3 * m - np.eye(3) * m.trace())
    require(
        np.isfinite(mu).all()
        and np.isfinite(theta).all()
        and abs(theta.trace()) < 1e-11
        and np.max(abs(theta - theta.T)) < 1e-11,
        "Unstable permanent moments",
    )
    np.testing.assert_allclose(
        mf.dip_moment(unit="AU", verbose=0) * BOHR, mu, rtol=0, atol=1e-10
    )
    return dict(mu=mu.tolist(), theta=theta.tolist())


def probe(base, xyz, x):
    mf, dm, _ = base
    a = ex.system(mf, xyz)
    other, other_dm, trace = ex.monomer(x)
    b = ex.system(other, x)
    matrix, info = ex.external(a, dm, b, other_dm)
    _, reverse = ex.external(b, other_dm, a, dm)
    error = abs(info["coulomb"] - reverse["coulomb"])
    require(error < 1e-6, "Asymmetric source")
    return matrix, dict(scf=trace, reciprocity=error, **info)


def run(root, parent):
    start = perf_counter()
    header_record = header()
    xyz, _ = k.water(root, parent)
    mf, operators, meta = quantum.electronic(dict(z=[8, 1, 1], xyz=xyz.tolist()))
    base = mf, mf.make_rdm1(), meta
    uniform, check = quantum.response(mf, operators[:3])
    fixed = moments(mf)
    print("isolated", fixed, uniform.trace() / 3, flush=True)
    stamps = []
    for i, (radius, vectors, draws) in enumerate(k.placements(xyz)):
        path = root / f"records/set-{i}.json"
        if path.exists():
            saved = c.read(path)
            require(
                saved["header"] == header_record
                and saved["sources"] == vectors.tolist()
                and saved["distance"] == radius
                and saved["draws"] == draws
                and len(saved["cases"]) == 8,
                "Unexpected older generation",
            )
            stamps.append(c.digest(path))
            continue
        operators = []
        cases = []
        for r in vectors:
            matrix, info = probe(base, xyz, r)
            cases.append(info)
            operators.append(matrix)
            print(
                radius,
                len(cases),
                info["reciprocity"],
                round(perf_counter() - start, 1),
                flush=True,
            )
        matrix, detail = quantum.response(mf, np.stack(operators))
        target = matrix * s.KCAL / BOHR**3
        require(
            detail["asymmetry"] * s.KCAL / BOHR**3 < 1e-5
            and np.linalg.eigvalsh(target).min() > 0,
            "Nonreciprocal external field matrix",
        )
        stamps.append(
            c.save(
                path,
                dict(
                    header=header_record,
                    distance=radius,
                    draws=draws,
                    sources=vectors.tolist(),
                    cases=cases,
                    diagnostics=detail,
                    target=target.tolist(),
                ),
            )
        )
        print("shell", radius, detail, stamps[-1], flush=True)
    out = dict(
        header=header_record,
        origin=xyz.tolist(),
        moments=fixed,
        scf=meta,
        uniform=uniform.tolist(),
        diagnostics=check,
        shells=stamps,
    )
    print(c.save(root / "records/supervision.json", out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    run(**vars(p.parse_args()))
