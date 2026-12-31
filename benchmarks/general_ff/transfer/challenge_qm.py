"""All-electron, density-fitted PBE0 checks for the transfer panel, including iodine."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import molpy as mp
import numpy as np

from reference import COULOMB, DEBYE

BASIS = {"default": "def2-tzvpd", "I": "dzvp"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=1)
def runtime():
    return digest(Path(mp._core.__file__))


def evaluate(args):
    from pyscf import __version__, dft, gto, lib
    from pyscf.data.nist import BOHR

    dst, record, threads, stamp, scales = args
    lib.num_threads(threads)
    start = time.monotonic()
    name = record["uid"] + "_base"
    path = dst / (name + ".npz")
    if path.exists():
        with np.load(path) as f:
            if (
                str(f["panel_hash"]) != stamp
                or str(f["calculator"]) != digest(Path(__file__))
                or "molpy_sha256" not in f
                or str(f["molpy_sha256"]) != runtime()
            ):
                raise ValueError("Inconsistent cached reference")
            return dict(cached=True, uid=record["uid"])
    x = np.asarray(record["x"], dtype=float)
    z = np.asarray(record["z"])
    nuclear, _ = mp.ff.charge.molecular_moments(x, z.astype(float))
    source = record["reference"]
    moment, _ = mp.ff.charge.molecular_moments(
        x, np.asarray(source["q"], dtype=float), np.asarray(source["mu"], dtype=float)
    )
    basis = BASIS if 53 in z else BASIS["default"]
    target = int(z.sum()) - record["net"]
    mol = gto.M(
        atom=[(int(k), tuple(u)) for k, u in zip(z, x, strict=True)],
        charge=record["net"],
        spin=0,
        basis=basis,
        unit="Angstrom",
        verbose=0,
        max_memory=4800,
    )
    if mol.nelectron != target or target % 2 or not np.array_equal(mol.atom_charges(), z):
        raise ValueError("Unexpected nuclear or electron count")
    mf = dft.RKS(mol, xc="pbe0").density_fit()
    mf.grids.level = 4
    mf.conv_tol = 1e-9
    mf.max_cycle = 80
    mf.kernel()
    fallback = not mf.converged
    if fallback:
        mf = mf.newton()
        mf.kernel()
    if not mf.converged:
        raise ValueError("No SCF convergence")
    dm = mf.make_rdm1()
    elec = float(np.einsum("ij,ji->", mf.get_ovlp(), dm))
    if not np.isfinite(elec) or abs(elec - target) > 1e-6:
        raise ValueError("Wrong electron count")
    dip = np.asarray(mf.dip_moment(unit="AU", verbose=0, origin=(0.0, 0.0, 0.0))) * BOHR
    # Independently form the charge-weighted first moment at the geometric centre.
    check = nuclear - np.einsum("aij,ji->a", mol.intor("int1e_r", comp=3), dm) * BOHR
    np.testing.assert_allclose(dip, check, rtol=0, atol=1e-9)
    data = {}
    with np.load(dst / "points.npz") as grids:
        for scale in scales:
            p = grids[name + "_" + str(scale)]
            nuc = mp.ff.charge.EspGrid(p, x).potential(z.astype(float))
            density = np.concatenate(
                [
                    np.einsum("pij,ij->p", mol.intor("int1e_grids", grids=p[i : i + 48] / BOHR), dm)
                    for i in range(0, len(p), 48)
                ]
            )
            data[str(scale)] = COULOMB * (nuc - density / BOHR)
    homo = float(mf.mo_energy[mf.mo_occ > 0].max())
    if not all(np.isfinite(y).all() for y in [*data.values(), dip, mf.e_tot, homo]):
        raise ValueError("Nonfinite QM reference")
    meta = dict(
        panel_hash=stamp,
        calculator=digest(Path(__file__)),
        molpy_sha256=runtime(),
        version=__version__,
        electrons=elec,
        energy=mf.e_tot,
        homo=homo,
        nao=mol.nao,
        iodine=bool(53 in z),
        newton=fallback,
        dipole=dip,
        seconds=time.monotonic() - start,
        threads=threads,
    )
    with open(path.with_suffix(".tmp"), "wb") as f:
        np.savez(f, **data, **meta)
    os.replace(path.with_suffix(".tmp"), path)
    diff = moment - dip
    return dict(
        uid=record["uid"],
        band=record["band"],
        seconds=round(meta["seconds"], 2),
        nao=mol.nao,
        newton=fallback,
        source_D=float(np.linalg.norm(diff) * DEBYE),
    )


def run(folder, workers, threads):
    file = folder / "panel.json"
    stamp = digest(file)
    panel = json.loads(file.read_text())
    if (
        stamp != (folder / "panel.sha256").read_text().split()[0]
        or digest(folder / "points.npz") != panel["points_sha256"]
        or digest(folder / "selection.json") != panel["selection"]
        or panel["grid_level"] != 4
        or panel["basis"] != BASIS
        or len(panel["records"]) != 160
    ):
        raise ValueError("Challenge panel mismatch")
    rows = panel["records"]
    # Check rare and multiply charged species early, then schedule larger graphs first.
    priority = [next(r for r in rows if r["band"] == k) for k in ("I", "Br", "cation2", "anion2")]
    order = priority + sorted(
        [r for r in rows if r not in priority],
        key=lambda r: -sum(3 if z == 1 else 8 if z < 11 else 12 for z in r["z"]),
    )
    failures = []
    with ProcessPoolExecutor(workers) as pool:
        jobs = {
            pool.submit(evaluate, (folder, r, threads, stamp, panel["scales"])): r["uid"]
            for r in order
        }
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                print(i, job.result(), flush=True)
            except Exception as exc:
                failures.append(jobs[job])
                print("FAILED", jobs[job], repr(exc), flush=True)
    if failures:
        raise ValueError(f"Missing references for {failures}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    run(args.folder, args.workers, args.threads)
