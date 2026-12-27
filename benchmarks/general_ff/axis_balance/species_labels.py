"""Restartable PBE0 references for the species-specific split. The held phase needs a seal."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import qm_provenance
import reference
from axis_balance import labels
from field_response.common import digest, read, require, save
from recorded_sources import sources_for
from transfer import challenge_qm as qm

PANEL = "d2f45ad734853e35992590cbc2283ae47cb1641f7da8a10e43105e8c3d01fff8"


def panel(root):
    receipt = root / "records/panel.json"
    code = sources_for(receipt)
    meta = read(receipt, PANEL)
    require(
        meta["program"] == code(Path(__file__).with_name("species_panel.py"))
        and meta["spec"] == digest(root / "evidence/spec.md")
        and meta["choice"] == digest(root / "evidence/choice.md")
        and meta["panel"] == labels.PANEL
        and meta["reference"] == code(reference.__file__)
        and meta["calculator"] == code(qm.__file__),
        "Panel mismatch",
    )
    return meta


def verify(path, row):
    with np.load(path, allow_pickle=False) as f:
        qm_provenance.calculator(f)
        err = abs(float(f["electrons"]) - sum(row["z"]))
        require(
            str(f["version"]) == "2.15.1"
            and str(f["panel_hash"]) == PANEL
            and int(f["threads"]) == 1
            and not bool(f["iodine"])
            and err < 1e-6
            and f["dipole"].shape == (3,)
            and float(f["seconds"]) > 0
            and int(f["nao"]) > 0
            and all(f[k].shape == (n,) for k, n in row["points"].items())
            and all(
                np.isfinite(f[k]).all()
                for k in ("dipole", "homo", "energy", "seconds", "1.6", "2.0")
            ),
            "Reference failed",
        )
        return dict(
            sha=digest(path),
            newton=bool(f["newton"]),
            elapsed=float(f["seconds"]),
            electron_error=err,
        )


def task(args):
    root, tmp, row = args
    file = root / "qm" / (row["uid"] + "_base.npz")
    if not file.exists():
        with tempfile.TemporaryDirectory(dir=tmp) as name:
            os.environ["PYSCF_TMPDIR"] = name
            from pyscf import lib

            lib.param.TMPDIR = name
            work = Path(name)
            scales = [1.6, 2.0]
            grids = {file.stem + "_" + str(s): labels.points(row, s) for s in scales}
            np.savez(work / "points.npz", **grids)
            qm_provenance.writer(qm)
            qm.evaluate((work, row, 1, PANEL, scales))
            src = work / file.name
            proof = verify(src, row)
            tmpfile = file.with_suffix(".partial")
            shutil.copyfile(src, tmpfile)
            require(digest(tmpfile) == proof["sha"], "Grid result copy failed")
            tmpfile.replace(file)
    info = verify(file, row)
    print(row["uid"], round(info["elapsed"], 1), flush=True)
    return row["uid"], info


def rows(root, held):
    return [r for r in panel(root)["rows"] if (r["split"] == "held") == held]


def calculate(root, tmp, workers, held):
    pool_rows = rows(root, held)
    require(len(pool_rows) == 256 and 1 <= workers <= 8, "Size or worker count")
    mode = "held" if held else "development"
    target = root / "records" / (mode + ".json")
    require(not target.exists(), "Phase finished")
    stamp = None
    if held:
        seal = root / "records/lock.json"
        lock = read(seal)
        require(
            lock["panel"] == PANEL
            and lock["selected"] == digest(root / "records/selected.json")
            and lock["fit"] == digest(root / "records/fit.json")
            and set(lock["predictions"]) == {r["uid"] for r in pool_rows}
            and lock["labels"] == sources_for(seal)(__file__),
            "Unsealed forecasts",
        )
        stamp = digest(seal)
    (root / "qm").mkdir(exist_ok=True)
    pool_rows.sort(key=lambda r: (-sum(r["z"]), r["uid"]))
    with ProcessPoolExecutor(workers) as pool:
        records = dict(pool.map(task, [(root, tmp, r) for r in pool_rows]))
    require(len(records) == len(pool_rows), "Incomplete reference")
    print(save(target, dict(program=digest(__file__), panel=PANEL, lock=stamp, rows=records)))


def references(root, held):
    receipt = root / "records" / ("held.json" if held else "development.json")
    meta = read(receipt)
    require(
        meta["panel"] == PANEL
        and meta["program"] == sources_for(receipt)(__file__)
        and meta["lock"] == (digest(root / "records/lock.json") if held else None)
        and len(meta["rows"]) == 256,
        "Labels changed",
    )
    for row in rows(root, held):
        uid = row["uid"]
        path = root / "qm" / (uid + "_base.npz")
        require(verify(path, row) == meta["rows"][uid], "Changed single point")
        with np.load(path, allow_pickle=False) as f:
            yield row, (reference.DEBYE * f["dipole"], f["1.6"], f["2.0"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tmp", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--held", action="store_true")
    calculate(**vars(parser.parse_args()))
