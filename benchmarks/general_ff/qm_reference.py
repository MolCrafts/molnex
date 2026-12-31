"""Calculate independent PBE0 references on the frozen panel. Run with PySCF."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import molpy as mp
import numpy as np

from reference import COULOMB, DEBYE


def evaluate(item):
    import pyscf
    from pyscf import dft, gto, lib
    from pyscf.data.nist import BOHR

    folder, record, kind, threads, panel_hash, level, scales = item
    key = f"{record['uid']}_{kind}"
    dst = folder / (key + ".npz")
    if dst.is_file():
        with np.load(dst) as data:
            if str(data["panel_hash"]) != panel_hash:
                raise ValueError("Stale QM output")
        return key, "cached"
    start = time.monotonic()
    lib.num_threads(threads)
    x = np.asarray(record["x"] if kind == "base" else record[kind]["x"])
    z = np.asarray(record["z"])
    mol = gto.M(
        atom=[(int(a), tuple(c)) for a, c in zip(z, x, strict=True)],
        charge=record["net"],
        spin=0,
        basis="def2-tzvpd",
        unit="Angstrom",
        verbose=0,
        max_memory=5500,
    )
    mf = dft.RKS(mol, xc="pbe0").density_fit()
    mf.grids.level = level
    mf.conv_tol = 1e-9
    mf.max_cycle = 80
    mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
    if not mf.converged:
        raise ValueError(f"SCF failed {key}")
    dm = mf.make_rdm1()
    dip = mf.dip_moment(unit="AU", verbose=0, origin=(0.0, 0.0, 0.0)) * BOHR
    result = dict(panel_hash=panel_hash, version=pyscf.__version__, dipole=dip, energy=mf.e_tot)
    with np.load(folder / "points.npz") as probes:
        for s in scales:
            p = probes[f"{key}_{s}"]
            nuc = mp.ff.charge.EspGrid(p, x).potential(z.astype(float))
            elec = np.concatenate(
                [
                    np.einsum("pij,ij->p", mol.intor("int1e_grids", grids=p[i : i + 64] / BOHR), dm)
                    for i in range(0, len(p), 64)
                ]
            )
            result[str(s)] = COULOMB * (nuc - elec / BOHR)
    result["seconds"] = time.monotonic() - start
    with open(dst.with_suffix(".tmp"), "wb") as f:
        np.savez(f, **result)
    os.replace(dst.with_suffix(".tmp"), dst)
    log = dict(seconds=round(result["seconds"], 2), net=record["net"])
    if kind == "base":
        q = np.array(record["reference"]["q"])
        mu = np.array(record["reference"]["mu"]).sum(0)
        log["dipole_error_physical_D"] = float(np.linalg.norm(q @ x + mu - dip) * DEBYE)
        log["dipole_error_previous_D"] = float(np.linalg.norm(q @ x - mu - dip) * DEBYE)
    return key, log


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    folder = args.folder
    panel_hash = hashlib.sha256((folder / "panel.json").read_bytes()).hexdigest()
    if panel_hash != (folder / "panel.sha256").read_text().split()[0]:
        raise ValueError("Panel changed")
    panel = json.loads((folder / "panel.json").read_text())
    if hashlib.sha256((folder / "points.npz").read_bytes()).hexdigest() != panel["points_sha256"]:
        raise ValueError("Points changed")
    tasks = [
        (folder, r, kind, args.threads, panel_hash, panel["grid_level"], panel["scales"])
        for kind in ("base", "alt")
        for r in panel["records"]
        if kind == "base" or r["alt"]
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (key, log) in enumerate(pool.map(evaluate, tasks), 1):
            print(i, key, log, flush=True)


if __name__ == "__main__":
    main()
