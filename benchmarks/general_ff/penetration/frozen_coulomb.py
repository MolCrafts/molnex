"""Rigid-monomer Coulomb reference. No graph predictions or learned parameters."""

from __future__ import annotations

import argparse
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import molpy as mp
import numpy as np

from pair_panel import SCALES, digest, read, write
from reference import COULOMB

BASIS = "aug-cc-pvdz"
PANEL = "5112cae21f67b2541bc681ef014d69d53194e181af19930760e9e9c6822e108d"


def molecule(t, side, pose, offset=0.0):
    from pyscf import gto

    x = mp.op.transform_points(np.asarray(t[side][pose]), np.eye(3), [offset, 0.0, 0.0])
    mol = gto.M(
        atom=[(z, tuple(p)) for z, p in zip(t["z"], x, strict=True)],
        unit="Angstrom",
        basis=BASIS,
        verbose=0,
        max_memory=2600,
        spin=0,
        charge=0,
    )
    np.testing.assert_allclose(mol.atom_coords(unit="Angstrom"), x, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(mol.atom_charges(), t["z"])
    return mol


def load_density(path, mol, label, code):
    with np.load(path, allow_pickle=False) as a:
        dm = a["dm"]
        if (
            str(a["panel"]) != PANEL
            or str(a["code"]) != code
            or str(a["name"]) != label
            or str(a["basis"]) != BASIS
            or dm.shape != (mol.nao, mol.nao)
        ):
            raise ValueError(f"Wrong density {label}")
        meta = dict(
            energy=float(a["energy"]),
            nao=mol.nao,
            dipole=float(a["dipole"]),
            version=str(a["version"]),
        )
    if not np.isfinite(dm).all() or np.max(abs(dm - dm.T)) > 1e-10:
        raise ValueError("Nonfinite or asymmetric density")
    overlap = mol.intor_symmetric("int1e_ovlp")
    electron = np.einsum("ij,ji->", dm, overlap)
    if (
        not abs(electron - mol.nelectron) < 1e-7
        or not np.max(abs(dm @ overlap @ dm - 2 * dm)) < 1e-7
    ):
        raise ValueError(f"Wrong restricted electron population {label}")
    return dm, dict(**meta, electrons=float(electron), hash=digest(path))


def monomer(task):
    from pyscf import __version__, lib, scf

    root, code, name, side, pose, t, nt = task
    lib.num_threads(nt)
    label = f"{name}-{side}-{pose}"
    path = root / "density" / (label + ".npz")
    mol = molecule(t, side, pose)
    if not path.exists():
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-11
        mf.conv_tol_grad = 1e-7
        mf.max_cycle = 100
        mf.kernel()
        if not mf.converged:
            mf = mf.newton()
            mf.kernel()
        if not mf.converged or not np.isfinite(mf.e_tot):
            raise ValueError("RHF convergence failure")
        dm = mf.make_rdm1()
        dipole = float(
            np.linalg.norm(mf.dip_moment(unit="AU", verbose=0, origin=(0.0, 0.0, 0.0)))
        )
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                dm=dm,
                energy=mf.e_tot,
                dipole=dipole,
                version=__version__,
                basis=BASIS,
                panel=PANEL,
                code=code,
                name=label,
            )
        os.replace(tmp, path)
    _, meta = load_density(path, mol, label, code)
    return label, meta


def electron_nuclear(a, dm, b):
    total = 0.0
    for z, center in zip(b.atom_charges(), b.atom_coords(), strict=True):
        with a.with_rinv_origin(center):
            total -= z * np.einsum("ij,ji->", dm, a.intor_symmetric("int1e_rinv"))
    return float(total)


def electron_electron(a, da, b, db):
    from pyscf.scf import jk

    j = jk.get_jk((a, a, b, b), db, scripts="ijkl,lk->ij", aosym="s4", hermi=1)
    return float(np.einsum("ij,ji->", da, j))


def classical(mol, dm):
    from pyscf.scf import hf

    j, _ = hf.get_jk(mol, dm, hermi=1, with_k=False)
    return float(
        mol.energy_nuc() + np.einsum("ij,ji->", dm, mol.intor_symmetric("int1e_nuc") + 0.5 * j)
    )


def difference(a, da, b, db):
    dm = np.zeros((a.nao + b.nao,) * 2)
    dm[: a.nao, : a.nao] = da
    dm[a.nao :, a.nao :] = db
    return classical(a + b, dm) - classical(a, da) - classical(b, db)


def coulomb(a, da, b, db, reverse, subtraction):
    from pyscf.data.nist import BOHR

    r = a.atom_coords()[:, None, :] - b.atom_coords()[None, :, :]
    nuc = a.atom_charges() @ (1 / np.linalg.norm(r, axis=2)) @ b.atom_charges()
    ab = electron_nuclear(a, da, b)
    ba = electron_nuclear(b, db, a)
    ee = electron_electron(a, da, b, db)
    # Use the same Å to kcal/mol convention as the static tables.
    conv = COULOMB / BOHR
    v = (nuc + ab + ba + ee) * conv
    re = conv * abs(ee - electron_electron(b, db, a, da)) if reverse else None
    de = abs(v - conv * difference(a, da, b, db)) if subtraction else None
    if (
        not all(np.isfinite(t) for t in (v, nuc, ab, ba, ee))
        or not max(re or 0.0, de or 0.0) < 1e-6
        or not (nuc > 0 and ab < 0 and ba < 0 and ee > 0)
    ):
        raise ValueError(("Inconsistent frozen Coulomb energy", v, re, de))
    return dict(
        energy=float(v),
        terms_Ha=[float(nuc), ab, ba, ee],
        reverse_error=re,
        subtraction_error=de,
    )


def dimer(task):
    from pyscf import lib
    from pyscf.data.nist import BOHR

    root, stamp, tables, pair, nt = task
    lib.num_threads(nt)
    code = stamp["code"]
    rows = []
    filename = root / "dimer" / f"{pair['id']:02d}.json"
    info = dict(
        **stamp,
        pair=pair["id"],
        left=pair["left"],
        right=pair["right"],
        kcal_mol_Ha=COULOMB / BOHR,
    )
    if filename.exists():
        record = read(filename)
        if not all(record[k] == v for k, v in info.items()) or len(record["values"]) != 18:
            raise ValueError("Wrong cached dimer")
        return pair["id"], digest(filename)
    inputs = {}
    for j, s in enumerate(pair["scans"]):
        for side in ("left", "right"):
            name = pair[side]
            mol = molecule(
                tables[name], side, s["pose"], s["shift"] if side == "right" else 0.0
            )
            tag = f"{name}-{side}-{s['pose']}"
            p = root / "density" / (tag + ".npz")
            dm, meta = load_density(p, mol, tag, code)
            inputs[tag] = meta["hash"]
            if side == "left":
                left, ldm = mol, dm
            else:
                right, rdm = mol, dm
        result = coulomb(
            left,
            ldm,
            right,
            rdm,
            j == 0 or j == 17,
            pair["id"] in (0, 12, 90) and j in (0, 5, 8, 15),
        )
        rows.append(dict(**result, factor=s["factor"], pose=s["pose"]))
    write(filename, dict(**info, densities=inputs, values=rows))
    return pair["id"], digest(filename)


def parallel(items, worker, n):
    out = {}
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=n) as pool:
        futures = {pool.submit(worker, item): i for i, item in enumerate(items)}
        for f in as_completed(futures):
            name, meta = f.result()
            if name in out:
                raise ValueError("Duplicate result")
            out[name] = meta
            print(
                worker.__name__,
                len(out),
                "/",
                len(futures),
                name,
                round(time.monotonic() - start, 2),
                flush=True,
            )
    return dict(sorted(out.items()))


def run(root, workers, threads, stage):
    p = read(root / "probes/panel.json", PANEL)
    if len(p["cases"]) != 91 or tuple(p["scales"]) != SCALES:
        raise ValueError("Unexpected panel")
    tables = p["monomers"]
    code = digest(Path(__file__))
    stamp = dict(panel=PANEL, code=code, basis=BASIS)
    for k in ("density", "dimer"):
        (root / k).mkdir(exist_ok=True)
    jobs = [
        (root, code, name, side, j, tables[name], threads)
        for name, side, j in itertools.product(tables, ("left", "right"), range(3))
    ]
    meta = parallel(jobs, monomer, workers)
    rot = {}
    for name in tables:
        group = [meta[f"{name}-{s}-{i}"] for s in ("left", "right") for i in range(3)]
        diffs = {key: float(np.ptp([m[key] for m in group])) for key in ("energy", "dipole")}
        if diffs["energy"] > 1e-8 or diffs["dipole"] > 2e-5:
            raise ValueError((name, diffs))
        rot[name] = diffs
    write(root / "density.json", dict(**stamp, densities=meta, rotation=rot))
    if stage == "density":
        return
    cases = p["cases"] if stage == "full" else [p["cases"][k] for k in (0, 90)]
    jobs = [(root, stamp, tables, pair, threads) for pair in cases]
    meta = parallel(jobs, dimer, workers)
    if stage == "full":
        write(
            root / "dimer.json",
            dict(**stamp, density=digest(root / "density.json"), files=meta),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--stage", choices=["density", "trial", "full"], default="full")
    opts = parser.parse_args()
    run(opts.root, opts.workers, opts.threads, opts.stage)
