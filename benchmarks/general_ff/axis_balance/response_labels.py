"""Independent QM references after the motion predictions have been frozen."""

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

LOCK = "988d71f70b520134863d1d2c74cdb409f2a6dd174c3ac4eaaf6e7d0b5d6a9019"


def load(root):
    receipt = root / "records/lock.json"
    code = sources_for(receipt)
    proof = read(receipt, LOCK)
    require(
        proof["fit"] == digest(root / "records/fit.json")
        and proof["program"] == code(Path(__file__).with_name("response_panel.py"))
        and proof["reference"] == code(reference.__file__)
        and proof["calculator"] == code(qm.__file__)
        and len(proof["rows"]) == len(proof["predictions"]) == 128,
        "Wrong forecast",
    )
    return proof


def verify(path, row):
    with np.load(path, allow_pickle=False) as f:
        qm_provenance.calculator(f)
        require(
            str(f["version"]) == "2.15.1"
            and str(f["panel_hash"]) == LOCK
            and int(f["threads"]) == 1
            and abs(f["electrons"] - sum(row["z"])) < 1.0e-6
            and f["dipole"].shape == (3,)
            and all(f[k].shape == (n,) for k, n in row["points"].items())
            and all(
                np.isfinite(f[k]).all()
                for k in ("dipole", "homo", "energy", "seconds", "1.6", "2.0")
            ),
            "Failed reference",
        )
        return dict(sha=digest(path), newton=bool(f["newton"]), seconds=float(f["seconds"]))


def task(args):
    root, tmp, row = args
    file = root / "qm" / (row["uid"] + "_base.npz")
    if not file.exists():
        with tempfile.TemporaryDirectory(dir=tmp) as d:
            from pyscf import lib

            os.environ["PYSCF_TMPDIR"] = d
            lib.param.TMPDIR = d
            path = Path(d)
            grid = {row["uid"] + "_base_" + str(s): labels.points(row, s) for s in (1.6, 2.0)}
            np.savez(path / "points.npz", **grid)
            qm_provenance.writer(qm)
            qm.evaluate((path, row, 1, LOCK, [1.6, 2.0]))
            src = path / file.name
            record = verify(src, row)
            part = file.with_suffix(".partial")
            shutil.copyfile(src, part)
            require(digest(part) == record["sha"], "Copy mismatch")
            part.replace(file)
            print(row["uid"], round(record["seconds"], 2), flush=True)
    return row["uid"], verify(file, row)


def calculate(root, tmp, workers):
    rows = load(root)["rows"]
    require(1 <= workers <= 5, "Unexpected parallelism")
    (root / "qm").mkdir(exist_ok=True)
    rows.sort(key=lambda r: (r["uid"][-1], r["distorted"], r["band"]))
    with ProcessPoolExecutor(workers) as pool:
        records = dict(pool.map(task, [(root, tmp, r) for r in rows]))
    require(len(records) == 128, "Missing results")
    print(
        save(
            root / "records/labels.json",
            dict(source=LOCK, program=digest(__file__), rows=records),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tmp", type=Path)
    p.add_argument("--workers", type=int, default=4)
    calculate(**vars(p.parse_args()))
