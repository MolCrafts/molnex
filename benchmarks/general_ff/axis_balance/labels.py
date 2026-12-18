"""Run the two frozen QM panels separately. One temporary directory per worker."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import qm_provenance
import reference as ref
from field_response.common import digest, read, require, save
from recorded_sources import sources_for
from transfer import challenge_qm as qm

PANEL = "3c7ffa55a8e05ea70b99847cae0bafa738448ebd1e1a8ece4f310def6995e95d"


def panel(root):
    receipt = root / "records/panel.json"
    code = sources_for(receipt)
    d = read(receipt, PANEL)
    require(
        d["panel"] == code(Path(__file__).with_name("panel.py"))
        and d["reference"] == code(ref.__file__)
        and d["calculator"] == code(qm.__file__)
        and d["radii"] == [1.6, 2.0],
        "Changed reference",
    )
    return d


def points(row, s):
    return ref.points(row["z"], np.asarray(row["x"]), (s,), count=48, phase=0.314159)


def verify(path, row):
    with np.load(path, allow_pickle=False) as a:
        qm_provenance.calculator(a)
        require(
            str(a["version"]) == "2.15.1"
            and int(a["threads"]) == 1
            and str(a["panel_hash"]) == PANEL
            and abs(float(a["electrons"]) - sum(row["z"])) < 1.0e-6
            and a["dipole"].shape == (3,)
            and all(a[k].shape == (n,) for k, n in row["points"].items())
            and all(
                np.isfinite(a[k]).all()
                for k in ("dipole", "homo", "energy", "seconds", "1.6", "2.0")
            ),
            "Wrong QM result",
        )
        return dict(sha=digest(path), seconds=float(a["seconds"]), newton=bool(a["newton"]))


def task(args):
    root, tmp, row = args
    name = row["uid"] + "_base"
    dest = root / "qm" / (name + ".npz")
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=tmp) as scratch:
            d = Path(scratch)
            os.environ["PYSCF_TMPDIR"] = scratch
            # lib.param.TMPDIR is set on first import in a worker process.
            from pyscf import lib

            lib.param.TMPDIR = scratch
            scales = [1.6, 2.0]
            grids = {name + "_" + str(s): points(row, s) for s in scales}
            np.savez(d / "points.npz", **grids)
            qm_provenance.writer(qm)
            qm.evaluate((d, row, 1, PANEL, scales))
            signature = verify(d / dest.name, row)
            partial = dest.with_suffix(".partial")
            shutil.copyfile(d / dest.name, partial)
            require(digest(partial) == signature["sha"], "Interrupted result")
            partial.replace(dest)
    v = verify(dest, row)
    print(row["uid"], round(v["seconds"], 2), flush=True)
    return row["uid"], v


def run(root, tmp, held, workers, pilot):
    d = panel(root)
    if held:
        lock = read(root / "records/lock.json")
        require(
            lock["panel"] == PANEL
            and lock["coefficients"] == digest(root / "records/selected.json"),
            "Model not frozen",
        )
    selected = [r for r in d["rows"] if (r["split"] == "held") == held]
    selected.sort(key=lambda r: (int(r["uid"][-1]), r["distorted"], r["split"], r["band"]))
    if pilot:
        require(not held, "No early scoring")
        selected = [r for r in selected if r["uid"].endswith("fit_0_0")]
    else:
        check = read(root / "records/pilot.json")
        require(
            check["program"] == sources_for(root / "records/pilot.json")(__file__)
            and len(check["rows"]) == 6,
            "Run pilot first",
        )
    require(
        len(selected) == (6 if pilot else (96 if held else 156)) and 1 <= workers <= 6,
        "Invalid panel size",
    )
    (root / "qm").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        output = dict(pool.map(task, [(root, tmp, r) for r in selected]))
    label = "pilot" if pilot else ("held" if held else "development")
    print(
        save(
            root / f"records/{label}.json",
            dict(program=digest(__file__), panel=PANEL, rows=output),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "tmp"):
        p.add_argument(k, type=Path)
    p.add_argument("--held", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
