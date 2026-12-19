"""Concurrent, independent single-thread reference partitions, only after 92 locks predictions."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import molpy as mp
import numpy as np
from pyscf import df, dft, gto, lib
from pyscf.data.nist import BOHR

from field_response import common as c
from field_response import quantum
from field_response.common import require
from water_fields import external as ex
from water_triples import audit
from water_triples import registry as r


def header(pin):
    require(
        c.digest(ex.__file__) == r.QM90
        and c.digest(quantum.__file__) == r.SOLVER
        and lib.num_threads() == 1
        and ex.s.KCAL == r.KCAL,
        "Changed electronic method",
    )
    return dict(
        lock=pin,
        analysis=r.signature(),
        electronic=quantum.header(r.GEOMETRY),
        counterpoise="all seven subsets in the trimer basis, fixed ABC grid, all auxiliary centers",
    )


def molecule(x, name):
    labels = [
        atom if group in name else "ghost-" + atom
        for group in "abc"
        for atom in ("O", "H", "H")
    ]
    mol = gto.M(
        atom=list(zip(labels, x.tolist(), strict=True)),
        basis=quantum.METHOD["basis"],
        unit="Angstrom",
        charge=0,
        spin=0,
        cart=False,
        max_memory=1900,
        verbose=0,
    )
    np.testing.assert_allclose(mol.atom_coords() * BOHR, x, rtol=0, atol=1e-10)
    require(mol.nao == 174 and mol.nelectron == 10 * len(name), "Missing ghost basis")
    return mol


def overlaps(mol, aux):
    return mol.intor_symmetric("int1e_ovlp"), aux.intor_symmetric("int1e_ovlp")


def full(x):
    xyz, _ = mp.op.center_points(x.reshape(9, 3))
    base = molecule(xyz, "abc")
    method = quantum.METHOD
    aux = df.addons.make_auxmol(base, method["aux"])
    ao, fit = overlaps(base, aux)
    grid = dft.gen_grid.Grids(base)
    grid.level = method["level"]
    grid.build(with_non0tab=True)
    weights = grid.weights.copy()
    points = grid.coords.copy()
    records = {}
    for name in r.SUBSETS:
        mol = molecule(xyz, name)
        auxmol = df.addons.make_auxmol(mol, method["aux"])
        a, b = overlaps(mol, auxmol)
        require(
            a.shape == ao.shape and b.shape == fit.shape, "Different counterpoise basis sizes"
        )
        da, db = float(np.max(abs(a - ao))), float(np.max(abs(b - fit)))
        require(max(da, db) < 1e-10, "Mismatched real and ghost functions")
        mf = dft.RKS(mol, xc=method["xc"]).density_fit(auxbasis=method["aux"])
        # Use the same quadrature for every subset. Ghost charges must not
        # change the atomic partition factors or trigger density pruning.
        mf.grids = grid
        mf.small_rho_cutoff = 0.0
        mf.conv_tol = method["tol"]
        mf.conv_tol_grad = 3.0e-7
        mf.max_cycle = method["limit"]
        mf.chkfile = None
        e = float(mf.kernel())
        require(
            mf.converged and np.isfinite(e) and mf.with_df.auxmol.nao == aux.nao,
            ("Failed counterpoise SCF", name),
        )
        np.testing.assert_array_equal(mf.grids.weights, weights)
        np.testing.assert_array_equal(mf.grids.coords, points)
        number = abs(float(np.einsum("ij,ji", mf.make_rdm1(), a)) - mol.nelectron)
        require(number < 1e-7, "Wrong counterpoise electron count")
        records[name] = dict(
            energy=e,
            charges=mol.atom_charges().tolist(),
            electrons=mol.nelectron,
            nao=mol.nao,
            naux=auxmol.nao,
            grid=len(weights),
            ao_error=da,
            aux_error=db,
            charge_error=number,
            converged=bool(mf.converged),
            cycles=int(mf.cycles),
        )
        print("SCF", name, records[name]["cycles"], da, db, number, flush=True)
    return float(
        r.SIGNS @ np.array([records[k]["energy"] for k in r.SUBSETS]) * r.KCAL
    ), records


def compute(row, meta):
    start = perf_counter()
    x = np.asarray(row["xyz"])
    require(x.shape == (3, 3, 3), "Expected OHH trimers")
    monomers = [ex.monomer(y) for y in x]
    linear = ex.sample(monomers, x, probe=row["number"] == 0)
    print(
        "leading",
        row["key"],
        linear["reciprocity"],
        round(perf_counter() - start, 1),
        flush=True,
    )
    energy, parts = full(x)
    return dict(
        header=meta,
        index=row["number"],
        key=row["key"],
        seed=row["seed"],
        xyz=row["xyz"],
        linear=linear,
        monomers=[m[2] for m in monomers],
        counterpoise=parts,
        full=energy,
    )


def commit(path, value):
    tmp = path.with_name(path.name + "." + uuid4().hex + ".partial")
    token = c.save(tmp, value)
    os.link(tmp, path)
    tmp.unlink()
    return token


def run(root, pin, approval, parts, part):
    start = perf_counter()
    rows = r.locked(root, pin)
    meta = header(pin)
    probe = root / "records/electronic-probe.json"
    if approval:
        base = c.read(probe, approval)
        require(
            base["header"] == meta
            and 0 <= part < parts <= 8
            and base["parts"] == 0
            and set(base["proofs"]) == {rows[0]["key"]},
            "Wrong pilot or partition",
        )
        init = c.read(root / "qm" / (rows[0]["key"] + ".json"), base["proofs"][rows[0]["key"]])
        audit.check(init, rows[0], meta)
        cases = [row for row in rows[1:] if (row["number"] - 1) % parts == part]
        output = root / f"records/part-{part}-{parts}.json"
    else:
        require(part == parts == 0, "First calibrate the fixed trimer")
        cases = rows[:1]
        output = probe
    require(not output.exists(), "Cannot replace accepted reference")
    (root / "qm").mkdir(exist_ok=True)
    proofs = {}
    checks = {}
    for row in cases:
        name = row["key"]
        path = root / "qm" / (name + ".json")
        current = c.read(path) if path.exists() else compute(row, meta)
        _, checks[name] = audit.check(current, row, meta)
        proofs[name] = c.digest(path) if path.exists() else commit(path, current)
        print(
            "verified",
            name,
            len(proofs),
            len(cases),
            round(perf_counter() - start, 1),
            checks[name],
            flush=True,
        )
    print(
        commit(
            output,
            dict(
                header=meta,
                part=part,
                parts=parts,
                approval=approval,
                proofs=proofs,
                checks=checks,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("--approval")
    p.add_argument("--parts", type=int, default=0)
    p.add_argument("--part", type=int, default=0)
    run(**vars(p.parse_args()))
