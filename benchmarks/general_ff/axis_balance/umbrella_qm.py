"""Restartable PBE0 references, with separate development and sealed confirmation runs."""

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

PANEL = "64ba3828f3916cbfa2b82cdca1f9e4936d2d98612ff48d7b184492dd030499e7"


def rows(root, held):
    receipt = root / "records/panel.json"
    code = sources_for(receipt)
    doc = read(receipt, PANEL)
    require(
        doc["program"] == code(Path(__file__).with_name("umbrella_panel.py"))
        and doc["plan"] == digest(root / "evidence/spec.md")
        and doc["source"] == labels.PANEL
        and doc["reference"] == code(reference.__file__)
        and doc["calculator"] == code(qm.__file__),
        "Unexpected panel",
    )
    selected = [r for r in doc["rows"] if (r["split"] == "held") == held]
    require(len(selected) == (480 if held else 1440), "Wrong geometry split")
    return selected


def verify(path, row):
    with np.load(path, allow_pickle=False) as data:
        qm_provenance.calculator(data)
        delta = abs(float(data["electrons"]) - sum(row["z"]))
        require(
            str(data["panel_hash"]) == PANEL
            and str(data["version"]) == "2.15.1"
            and int(data["threads"]) == 1
            and not bool(data["iodine"])
            and delta < 1e-6
            and data["dipole"].shape == (3,)
            and float(data["seconds"]) > 0
            and int(data["nao"]) > 0
            and all(data[k].shape == (n,) for k, n in row["points"].items())
            and all(
                np.isfinite(data[k]).all()
                for k in ("dipole", "energy", "homo", "seconds", "1.6", "2.0")
            ),
            "Invalid electrostatic reference",
        )
        return dict(
            sha=digest(path),
            electron_error=delta,
            newton=bool(data["newton"]),
            seconds=float(data["seconds"]),
        )


def calculate(args):
    root, tmp, row = args
    out = root / "qm" / (row["uid"] + "_base.npz")
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            os.environ["PYSCF_TMPDIR"] = folder
            from pyscf import lib

            lib.param.TMPDIR = folder
            d = Path(folder)
            scales = [1.6, 2.0]
            np.savez(
                d / "points.npz",
                **{out.stem + "_" + str(s): labels.points(row, s) for s in scales},
            )
            qm_provenance.writer(qm)
            qm.evaluate((d, row, 1, PANEL, scales))
            src = d / out.name
            result = verify(src, row)
            partial = out.with_suffix(".partial")
            shutil.copyfile(src, partial)
            require(digest(partial) == result["sha"], "Damaged copy")
            partial.replace(out)
    proof = verify(out, row)
    print(row["uid"], round(proof["seconds"], 1), flush=True)
    return row["uid"], proof


def seal(root, data):
    rec = root / "records"
    path = rec / "lock.json"
    obj = read(path)
    require(
        obj["panel"] == PANEL
        and obj["labels"] == sources_for(path)(__file__)
        and obj["selected"] == digest(rec / "selected.json")
        and obj["fit"] == digest(rec / "fit.json")
        and obj["choice"] == digest(root / "evidence/choice.md")
        and set(obj["predictions"]) == {r["uid"] for r in data},
        "No complete set of frozen forecasts",
    )
    return digest(path)


def report(root, held):
    return root / "records" / ("held.json" if held else "development.json")


def run(root, tmp, workers, held):
    data = rows(root, held)
    target = report(root, held)
    require(1 <= workers <= 8 and not target.exists(), "Invalid concurrency or completed phase")
    token = seal(root, data) if held else None
    (root / "qm").mkdir(exist_ok=True)
    data.sort(key=lambda r: (-sum(r["z"]), r["uid"]))
    with ProcessPoolExecutor(workers) as pool:
        output = dict(pool.map(calculate, [(root, tmp, r) for r in data]))
    require(len(output) == len(data), "Missing geometries")
    print(save(target, dict(program=digest(__file__), panel=PANEL, lock=token, rows=output)))


def references(root, held):
    data = rows(root, held)
    info = read(report(root, held))
    require(
        info["program"] == sources_for(report(root, held))(__file__)
        and info["panel"] == PANEL
        and info["lock"] == (seal(root, data) if held else None)
        and len(info["rows"]) == len(data),
        "Invalid label receipt",
    )
    for row in data:
        uid = row["uid"]
        path = root / "qm" / (uid + "_base.npz")
        require(verify(path, row) == info["rows"][uid], "Reference changed")
        with np.load(path, allow_pickle=False) as f:
            yield row, (reference.DEBYE * f["dipole"], f["1.6"], f["2.0"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tmp", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--held", action="store_true")
    run(**vars(parser.parse_args()))
