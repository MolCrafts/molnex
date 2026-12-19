"""Verify the energy decomposition, both signs and all three Cartesian derivatives."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf.scf.hf import get_jk

from coulomb_force import translation as tr
from generalization import density, dft
from medium_coulomb import basis, project
from medium_coulomb.approval import require
from rigid_force.references import digest, write

SPEC = "476fbe729d3de0675ea2e8acfded10c99b28b57f3f2537e1a4de4576bc07ba0b"
STEPS = (4e-4, 2e-4)


def verify(root):
    require(digest(root / "evidence/spec.md") == SPEC, "Changed protocol")
    return dict(
        spec=SPEC,
        calibrate=digest(Path(__file__)),
        implementation=digest(Path(tr.__file__)),
        project=digest(Path(project.__file__)),
        basis=digest(Path(basis.__file__)),
    )


def water():
    a = density.isolated([8, 1, 1], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], dft.method())
    b = density.isolated([1, 1], [[2.85, 0.51, 0.7], [3.31, 0.01, 0.4]], dft.method())
    mol = basis.molecule(a["z"] + b["z"], np.vstack((a["x"], b["x"])))
    return a, b, mol


def exact_ee(a, b, mol):
    n = len(a["dm"])
    buf = np.zeros((mol.nao, mol.nao))
    buf[:n, :n] = a["dm"]
    j = get_jk(mol, buf, with_k=False)[0]
    return float(np.einsum("ij,ij", j[n:, n:], b["dm"])) * dft.KCAL


def numerical(a, b, mol, left, right, direct):
    n = len(a["z"])
    x = mol.atom_coords(unit="Angstrom")

    def energy(d):
        r = x.copy()
        r[:n] -= 0.5 * d
        r[n:] += 0.5 * d
        q = basis.molecule(a["z"] + b["z"], r)
        ret = [e * dft.KCAL for e in project.compute(a, b, q, left, right)["terms"]]
        if direct:
            ret.append(exact_ee(a, b, q))
        return np.array(ret)

    fd = []
    for h in STEPS:
        fd.append(np.stack([(energy(-v * h) - energy(v * h)) / (2 * h) for v in np.eye(3)], 1))
    return (4 * fd[1] - fd[0]) / 3, fd


def test(a, b, mol, left, right, direct=False, reference=None):
    start = perf_counter()
    r = tr.evaluate(a, b, mol, left, right)
    work = perf_counter() - start
    if not reference:
        reference = project.compute(a, b, mol, left, right)
    err = np.abs(np.array(reference["terms"]) * dft.KCAL - r["terms"])
    back = basis.molecule(
        b["z"] + a["z"], np.roll(mol.atom_coords(unit="Angstrom"), len(b["z"]), axis=0)
    )
    rev = tr.evaluate(b, a, back, right, left)
    force = np.array(r["forces"])
    swap = abs(force + np.array(rev["forces"])[[0, 2, 1, 3]])
    print(
        "computed",
        round(work, 2),
        r["energy"],
        r["force"],
        float(err.max()),
        float(swap.max()),
        flush=True,
    )
    numeric, fd = numerical(a, b, mol, left, right, direct)
    df = force - numeric[:4]
    peak = float(max(abs(df).max(), abs(df.sum(0)).max()))
    energy = float(max(err.max(), abs(r["energy"] - reference["coulomb"])))
    exchange = float(max(swap.max(), abs(np.add(rev["force"], r["force"])).max()))
    print(
        "energy",
        energy,
        "exchange",
        exchange,
        "force",
        peak,
        "term maxima",
        abs(df).max(1).tolist(),
        flush=True,
    )
    check = dict(energy=energy, force=peak, exchange=exchange)
    if direct:
        exact = numeric[4] + numeric[:3].sum(0)
        fj = np.array(r["force"])
        cosine = float(exact @ fj / (np.linalg.norm(exact) * np.linalg.norm(fj)))
        err = float(abs(exact - fj).max())
        print("direct", exact.tolist(), cosine, err, flush=True)
        check.update(cosine=cosine, direct=err)
    return dict(
        check=check,
        raw=r,
        reverse=rev,
        numeric=numeric.tolist(),
        fd=[x.tolist() for x in fd],
        seconds=perf_counter() - start,
        cost=work,
        steps=STEPS,
    )


def valid(quality, direct):
    return (
        0 <= quality["energy"] < 2e-6
        and 0 <= quality["force"] < 5e-4
        and 0 <= quality["exchange"] < 1e-5
        and (not direct or (quality["cosine"] > 0.999 and quality["direct"] < 0.01))
    )


def main(root, source, contacts, idx, out):
    receipt = verify(root)
    direct = idx < 0
    dest = root / "pilot" / out
    require(not dest.exists(), "Calibration exists")
    if direct:
        basis.environment()
        a, b, mol = water()
        origin = dict(kind="water-hydrogen")
        reference = None
    else:
        from coulomb_force.dataset import Data

        data = Data(source, contacts, "fit")
        i, j = data.roster.probes()[idx]
        a, b, mol, left, right, reference = data.frame(i, j)
        origin = dict(kind="fit", index=i, pose=j, source=data.link)
    if direct:
        left, right = project.own(a), project.own(b)
    result = test(a, b, mol, left, right, direct, reference)
    status = valid(result["check"], direct)
    print(
        write(
            dest,
            dict(implementation=receipt, index=idx, origin=origin, passed=status, result=result),
        )
    )
    require(status, "Rigid Coulomb force validation failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "contacts"):
        p.add_argument(k, type=Path)
    p.add_argument("idx", type=int, choices=range(-1, 6))
    p.add_argument("out")
    main(**vars(p.parse_args()))
