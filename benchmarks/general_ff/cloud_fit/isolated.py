"""Gas-phase electrostatic anchors from the isolated fit and dev RKS density matrices.

One canonical orientation from the recorded *training-side* contacts per graph.
The rotation and origin exactly match the PySCF AO basis for the density.
No cluster energies or force-field outputs enter this program.
"""

from __future__ import annotations

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import molpy as mp
import numpy as np
import pyscf
from pyscf import gto, scf
from pyscf.data.nist import BOHR

from generalization.dft import method
from nonbonded.identity import digest, read, save
from reference import COULOMB, DEBYE, points

POSES = "6f70472e006c7cf78fe26f100002ceeb428de383ffa6b9ffa5d7fd405bc341ba"
ISOLATED = "c2e27f78e02f8e04b3a5d84a155db3e7019742da22b3d1fac453368bce741531"
SPEC = "061602060a0392c94f8936771363109f742b59af962ac80b122b02376039c160"
SCALES = (1.0, 1.2, 1.6, 2.0)
COUNT = 80
PHASE = 0.31


def one(job):
    root, uid, site, z, coords, stamp, split = job
    src = root / "qm" / "isolated" / (site + ".npz")
    label = read(src.with_suffix(".json"), stamp)
    if label["array"] != digest(src) or label["name"] != site or label["input"] != POSES:
        raise ValueError("Different density")
    with np.load(src) as f:
        dm, v = f["dm"], f["v"]
    x = np.asarray(coords)
    mol = gto.M(
        atom=list(zip(z, x.tolist(), strict=True)),
        basis=method()["basis"],
        unit="Angstrom",
        charge=0,
        spin=0,
        verbose=0,
        max_memory=1900,
        cart=False,
    )
    if (
        label["report"]["nao"] != mol.nao_nr()
        or dm.shape != (mol.nao_nr(),) * 2
        or abs(label["nuc"] - mol.energy_nuc()) > 1e-10
        or not np.isfinite(dm).all()
    ):
        raise ValueError("Changed atom or basis order")
    np.testing.assert_allclose(mol.atom_coords() * BOHR, x, atol=1e-11, rtol=0)
    np.testing.assert_allclose(mol.intor_symmetric("int1e_nuc"), v, atol=1e-10, rtol=1e-12)
    np.testing.assert_allclose(dm, dm.T, atol=1e-10, rtol=0)
    electron = abs(np.einsum("ij,ji", mol.intor("int1e_ovlp"), dm) - sum(z))
    if not electron <= 1e-7:
        raise ValueError("Expected neutral density")
    nuclear, _ = mp.ff.charge.molecular_moments(x, np.asarray(z, dtype=float))
    electronic = np.einsum("aij,ji->a", mol.intor("int1e_r", comp=3), dm) * BOHR
    moment = (nuclear - electronic) * DEBYE
    direct = scf.hf.dip_moment(mol, dm, unit="AU", verbose=0) * BOHR * DEBYE
    np.testing.assert_allclose(moment, direct, atol=1e-9, rtol=0)
    grids = [points(z, x, (s,), count=COUNT, phase=PHASE) for s in SCALES]
    p = np.concatenate(grids)
    val = np.concatenate(
        [
            np.einsum("pij,ij->p", mol.intor("int1e_grids", grids=p[i : i + 64] / BOHR), dm)
            for i in range(0, len(p), 64)
        ]
    )
    err = 0.0
    for i in np.cumsum([0] + [len(g) for g in grids[:-1]]):
        with mol.with_rinv_origin(p[i] / BOHR):
            target = np.einsum("ij,ji", mol.intor_symmetric("int1e_rinv"), dm)
        err = max(err, float(abs(target - val[i]) * COULOMB / BOHR))
    nuc = mp.ff.charge.EspGrid(p, x).potential(np.asarray(z, dtype=float))
    esp = COULOMB * (nuc - val / BOHR)
    if err > 1e-7 or min(map(len, grids)) <= 0 or not np.isfinite(esp).all():
        raise ValueError(("Changed grid integral", uid, err))
    record = dict(
        id=uid,
        orientation=site,
        phase=split,
        source=stamp,
        points=list(map(len, grids)),
        atoms=len(z),
        direct=err,
        electron=float(electron),
    )
    return record, dict(x=x, z=np.array(z), mu=moment[None, :], esp=esp, surface=p)


def tasks(root):
    b = read(root / "data/poses.json", POSES)
    hashes = read(root / "qm/isolated.json", ISOLATED)
    if hashes["input"] != POSES:
        raise ValueError("Geometry changed")
    origins = {}
    for item in b["records"]:
        if item["split"] not in {"fit", "dev"}:
            continue
        for pair in item["poses"]:
            for key, orient in (("left", "a"), ("right", "b")):
                group = item[key]
                site = pair[orient]
                view = b["orientations"][site]
                if view["id"] != group or b["role"][group] == "confirm":
                    raise ValueError("Incorrect monomer")
                origins.setdefault(group, []).append((item["split"] != "fit", site))
    for uid in sorted(origins):
        dev, site = min(origins[uid])
        graph = b["monomers"][uid]
        view = b["orientations"][site]
        stamp = hashes["records"][site]["file"]
        yield root, uid, site, graph["z"], view["x"], stamp, "dev" if dev else "fit"


def stage(root, work, workers):
    if (
        not 1 <= workers <= 8
        or pyscf.__version__ != "2.15.1"
        or digest(work / "evidence/acceptance.md") != SPEC
    ):
        raise ValueError("Unexpected runtime")
    jobs = list(tasks(root))
    if len(jobs) != 265 or sum(j[-1] == "fit" for j in jobs) != 242:
        raise ValueError("Different split")
    records = []
    columns = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for entry, fields in pool.map(one, jobs):
            records.append(entry)
            for k, v in fields.items():
                columns.setdefault(k, []).append(v)
            if len(records) % 32 == 0:
                print(len(records), max(r["direct"] for r in records), flush=True)
    out = work / "records/isolated.npz"
    np.savez(out, **{k: np.concatenate(v) for k, v in columns.items()})
    stats = dict(
        graphs=len(records),
        points=sum(sum(r["points"]) for r in records),
        max_integral=max(r["direct"] for r in records),
        max_electron=max(r["electron"] for r in records),
    )
    info = dict(
        spec=SPEC,
        records=records,
        stats=stats,
        method=method(),
        arrays=digest(out),
        scales=SCALES,
        count=COUNT,
        phase=PHASE,
        code=digest(Path(__file__)),
        poses=POSES,
        isolated=ISOLATED,
        unit=dict(energy="kcal/mol/e", dipole="D", coords="angstrom"),
        version=pyscf.__version__,
    )
    print(stats, save(out.with_suffix(".json"), info))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=4)
    stage(**vars(p.parse_args()))
