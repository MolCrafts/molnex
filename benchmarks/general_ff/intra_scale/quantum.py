"""Only isolated rigid conformer single points. CPU RKS and full-response gradients from PySCF."""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from pyscf.data.nist import BOHR

from generalization import dft
from intra_scale import plan, seal
from torsion_scan import common as c

GEOMETRY = "3dfcac579d0558264927fd6f2c4acb12f9c2fae2c25c5c61f0da0ab13e7e5fc5"
SCF = "1b115dd243390cd0b226b4915152a3a126863b5468a9bb389f889a367af99d78"
PILOT = "tertbutanol-CO"


def point(info, j):
    start = time.monotonic()
    x = np.asarray(info["xyz"][j], float)

    def analytic(mol, solver, dm, row):
        grad = solver.nuc_grad_method()
        grad.auxbasis_response = True
        grad.grid_response = True
        f = -np.asarray(grad.kernel(), float) * dft.KCAL / BOHR
        t = plan.project(info, x, f)
        row.update(
            torque=t.tolist(),
            force=f.tolist(),
            net=float(np.linalg.norm(f.sum(0))),
            wall=time.monotonic() - start,
        )

    stats, _ = dft.scf(info["molecule"]["z"], x, dft.method(), gpu=False, observe=analytic)
    stats.update(index=j, energy_kcal_mol=stats["energy"] * dft.KCAL)
    return stats


def check(r):
    c.require(
        r["net"] < 0.002
        and r["electron_error"] < 1.0e-7
        and r["cycles"] <= 80
        and np.isfinite(r["energy"])
        and r["energy_kcal_mol"] == r["energy"] * dft.KCAL
        and np.isfinite(r["force"]).all()
        and np.isfinite(r["torque"]).all(),
        "Invalid RKS or gradient",
    )


def derivative(rows):
    r = {v["index"]: v for v in rows}
    for j in c.AUX:
        check(r[j])
    return c.diff(
        {j: v["energy_kcal_mol"] for j, v in r.items()}, {j: v["torque"][0] for j, v in r.items()}
    )


def fingerprint(predictions):
    env = dft.versions(False)
    c.require(
        c.digest(dft.__file__) == SCF
        and env["pyscf"] == "2.15.1"
        and env["numpy"] == "2.2.6"
        and 1 <= env["threads"] <= 6,
        "Changed CPU method",
    )
    return dict(
        design=GEOMETRY,
        predictions=predictions,
        spec=plan.SPEC,
        scf=SCF,
        source=c.digest(__file__),
        libraries=env,
        method=dft.method(),
        hartree_to_kcal_mol=dft.KCAL,
        bohr_A=float(BOHR),
    )


def save_one(folder, header, k, info, j):
    path = folder / f"{k}-{j:02d}.json"
    if path.exists():
        r = c.read(path)
        c.require(
            r["header"] == header and r["scan"] == k and r["point"]["index"] == j,
            "Unexpected existing point",
        )
        stats = r["point"]
    else:
        stats = point(info, j)
        check(stats)
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            new = Path(tmp) / "observation.json"
            c.save(new, dict(header=header, scan=k, point=stats))
            os.link(new, path)
    check(stats)
    c.require(
        len(stats["torque"]) == len(plan.axes(k))
        and np.max(abs(plan.project(info, info["xyz"][j], stats["force"]) - stats["torque"]))
        < 1e-10,
        "Unreproducible projection",
    )
    print(k, j, round(stats["wall"], 2), stats["cycles"], stats["net"], flush=True)
    return stats


def run(a):
    lock = seal.locked(a.root, a.predictions)
    c.require(lock["design"] == GEOMETRY, "Changed scan plan")
    header = fingerprint(a.predictions)
    scans = plan.test_data(a.root, GEOMETRY)
    if not a.approval:
        c.require(a.index == 0 and a.workers == 1, "Pilot needs one worker")
        path = a.root / "evidence/pilot.json"
        rows = [save_one(a.root / "qm", header, PILOT, scans[PILOT], j) for j in c.AUX]
        diff = derivative(rows)
        h = dict(header=header, points=rows, error=diff, passed=diff < 0.01)
        print(h["passed"], diff, c.save(path, h))
        c.require(h["passed"], "Gradient sign or units")
        return
    original = c.read(a.root / "evidence/pilot.json", a.approval)
    c.require(
        original["header"] == header
        and original["passed"]
        and derivative(original["points"]) == original["error"] < 0.01,
        "Unverified CPU pilot",
    )
    c.require(
        0 <= a.index < a.workers <= 5
        and len(os.sched_getaffinity(0)) >= header["libraries"]["threads"],
        "Unexpected work assignment",
    )
    tasks = seal.tasklist()
    records = {}
    for k, j in tasks[a.index :: a.workers]:
        r = save_one(a.root / "qm", header, k, scans[k], j)
        if k == PILOT and j in c.AUX:
            c.require(r == original["points"][c.AUX.index(j)], "Pilot sample changed")
        path = a.root / "qm" / f"{k}-{j:02d}.json"
        records[path.name] = c.digest(path)
    print(
        c.save(
            a.root / "records" / f"worker-{a.workers}-{a.index}.json",
            dict(pilot=a.approval, worker=a.index, count=a.workers, files=records),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("predictions")
    p.add_argument("--approval")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    run(p.parse_args())
