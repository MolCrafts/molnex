"""Coupled linear response of a water molecule in two frozen molecular potentials."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import molpy as mp
import numpy as np
from pyscf import lib
from pyscf.data.nist import BOHR
from pyscf.scf import jk

from field_response import common as c
from field_response import quantum
from field_response.common import require
from water_fields import setup as s


def signature():
    require(
        c.digest(quantum.__file__) == s.SOLVER and lib.num_threads() == 1,
        "Different frozen reference method",
    )
    return dict(**s.signature(), pyscf=quantum.header(s.NATIVE), program=c.digest(__file__))


def monomer(x):
    row = dict(z=[8, 1, 1], xyz=x.tolist())
    mf, _, meta = quantum.electronic(row)
    np.testing.assert_allclose(
        mf.mol.atom_coords() * BOHR, mp.op.center_points(x)[0], rtol=0, atol=1e-10
    )
    return mf, mf.make_rdm1(), meta


def system(mf, x):
    mol = mf.mol.set_geom_(x, unit="Angstrom", inplace=False)
    np.testing.assert_allclose(mol.atom_coords() * BOHR, x, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        mol.intor_symmetric("int1e_ovlp"), mf.get_ovlp(), atol=2e-12, rtol=0
    )
    return mol


def potential(mol, dm, r, *, field=True):
    """Potential of all frozen charges and electric field on a positive unit test charge in a.u."""
    coords = mol.atom_coords()
    dist = mp.op.vector_lengths(coords - r)
    require(float(dist.min()) > 1, "Point on top of a foreign nucleus")
    grid = mp.ff.charge.EspGrid(r[None, :], coords)
    values, electric = grid.site_potential_field(mol.atom_charges().astype(float))
    with mol.with_rinv_origin(r):
        phi = values.sum() - np.einsum("ij,ji", dm, mol.intor_symmetric("int1e_rinv"))
        if not field:
            return float(phi)
        ip = mol.intor("int1e_iprinv", comp=3)
        f = electric[0].sum(0) + 2 * np.einsum("ij,kji->k", dm, ip)
        return float(phi), f


def check_field(mol, dm, r, exact):
    h = 0.0005
    rows = []
    for dx in (h, h / 2):
        values = []
        for d in dx * np.eye(3):
            plus = potential(mol, dm, r + d, field=False)
            minus = potential(mol, dm, r - d, field=False)
            values.append((minus - plus) / (2 * dx))
        rows.append(np.asarray(values))
    err = float(np.max(abs((4 * rows[1] - rows[0]) / 3 - exact)))
    require(err < 1e-8, ("Potential gradient mismatch", err))
    return err


def external(a, dma, b, dmb):
    """One-electron operator on the acceptor a due to the source b. No exchange."""
    matrix = jk.get_jk((a, a, b, b), dmb, scripts="ijkl,lk->ij", aosym="s4", hermi=1)
    for z, r in zip(b.atom_charges(), b.atom_coords(), strict=True):
        with a.with_rinv_origin(r):
            matrix -= z * a.intor_symmetric("int1e_rinv")
    require(
        matrix.shape == dma.shape
        and np.isfinite(matrix).all()
        and np.max(abs(matrix - matrix.T)) < 1e-10,
        "Non-Hermitian potential",
    )
    phi = []
    fields = []
    error = 0.0
    for r in a.atom_coords():
        value, f = potential(b, dmb, r)
        error = max(error, check_field(b, dmb, r, f))
        phi.append(value)
        fields.append(f / BOHR**2)
    total = (np.einsum("ij,ji", dma, matrix) + a.atom_charges() @ phi) * s.KCAL
    return matrix, dict(
        coulomb=float(total), field=np.asarray(fields).tolist(), difference=error
    )


def finite(mf, operators, target):
    """Central electronic differences. Nuclear terms are linear in the applied potentials."""
    h0 = mf.get_hcore()
    initial = mf.make_rdm1()
    estimates = []
    for step in (1e-3, 5e-4):
        values = []
        for j in (0, 1):
            moments = []
            for sign in (-1.0, 1.0):
                test = mf.copy()
                matrix = h0 + sign * step * operators[j]
                test.get_hcore = lambda *args, h=matrix: h
                test.conv_tol = 1e-13
                test.conv_tol_grad = 1e-9
                test.kernel(dm0=initial.copy())
                require(test.converged, "Finite external field SCF failed")
                moments.append(np.einsum("ij,ji", test.make_rdm1(), operators[1 - j]))
            values.append((moments[1] - moments[0]) * s.KCAL / (2 * step))
        estimates.append(values)
    fine = np.array(estimates)
    extrapolated = (4 * fine[1] - fine[0]) / 3
    delta = float(np.max(abs(np.r_[fine.ravel(), extrapolated] - target)))
    require(
        delta < 1e-4,
        ("Coupled cross term does not match finite fields", target, fine, extrapolated),
    )
    np.testing.assert_array_equal(initial, mf.make_rdm1())
    return dict(
        steps=[0.001, 0.0005],
        values=fine.tolist(),
        richardson=extrapolated.tolist(),
        delta=delta,
    )


def sample(monomers, x, probe):
    mols = [system(m[0], r) for m, r in zip(monomers, x, strict=True)]
    rows = []
    for i, (mf, dm, _) in enumerate(monomers):
        cols = [q for q in range(3) if q != i]
        data = [external(mols[i], dm, mols[j], monomers[j][1]) for j in cols]
        v = np.stack([matrix for matrix, _ in data])
        # The 84 routine reports -Tr(V_i dD_j) times a0^3 for position operators.
        # Here V is already a potential energy, so undo both conversions.
        tensor, info = quantum.response(mf, v)
        cross = float(-tensor[0, 1] * s.KCAL / BOHR**3)
        mutual = float(info["asymmetry"] * s.KCAL / BOHR**3)
        require(mutual < 1e-5, ("Nonreciprocal second-order energy", mutual))
        fd = finite(mf, v, cross) if probe and i == 0 else None
        rows.append(
            dict(
                target=i,
                partners=cols,
                sources={str(j): r[1] for j, r in zip(cols, data, strict=True)},
                cross=cross,
                mutual=mutual,
                checks=info,
                fd=fd,
            )
        )
    delta = max(
        abs(rows[i]["sources"][str(j)]["coulomb"] - rows[j]["sources"][str(i)]["coulomb"])
        for i in range(3)
        for j in range(i)
    )
    require(delta < 1e-6, ("Asymmetric electrostatic interaction", delta))
    return dict(sites=rows, reciprocity=delta, cross=sum(row["cross"] for row in rows))


def run(root, source, work, approval):
    start = perf_counter()
    header = signature()
    geometry = list(s.geometry(root, source, work))
    pilot = root / "records/probe.json"
    if approval:
        old = c.read(pilot, approval)
        require(
            old["header"] == header
            and old["parameters"] == geometry[0][2]
            and old["tag"] == s.TAGS[0]
            and old["values"][0]["sites"][0]["fd"]["delta"] < 1e-4,
            "Unapproved real local fields",
        )
        geometry = geometry[1:]
    else:
        geometry = geometry[:1]
    stamps = {} if not approval else {s.TAGS[0]: approval}
    for tag, x, stamp in geometry:
        dest = root / "records" / (tag + ".json") if approval else pilot
        if dest.exists():
            saved = c.read(dest)
            require(
                approval
                and saved["tag"] == tag
                and saved["parameters"] == stamp
                and saved["header"] == header
                and len(saved["values"]) == len(s.SCALES)
                and saved["approval"] == approval,
                "Stale output",
            )
            stamps[tag] = c.digest(dest)
            continue
        monomers = [monomer(r) for r in x]
        print(tag, "scf", round(perf_counter() - start, 2), flush=True)
        values = []
        for scale in s.SCALES:
            result = sample(monomers, s.expand(x, scale), not approval and scale == 1.0)
            values.append(dict(result, scale=scale))
            print(
                tag,
                scale,
                result["cross"],
                result["reciprocity"],
                result["sites"][0]["fd"],
                round(perf_counter() - start, 2),
                flush=True,
            )
        stamps[tag] = c.save(
            dest,
            dict(
                header=header,
                parameters=stamp,
                approval=approval,
                tag=tag,
                isolated=[m[2] for m in monomers],
                values=values,
            ),
        )
    if approval:
        require(set(stamps) == set(s.TAGS), "Missing water sample")
        print(c.save(root / "records/electronic.json", dict(header=header, stamps=stamps)))
    else:
        print(stamps[s.TAGS[0]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "work"):
        p.add_argument(k, type=Path)
    p.add_argument("--approval")
    run(**vars(p.parse_args()))
