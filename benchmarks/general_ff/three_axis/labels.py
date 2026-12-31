"""Run a single bounded queue for the frozen symmetry probes."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np

import qm_provenance
from field_response import common as c
from recorded_sources import sources_for
from transfer import challenge_qm as qm

LOCK = "ff63c2bbb9a4047885416dfb98f7f8c87a992a5c13085215e05709f519eda321"


def load(root):
    proof = c.read(root / "records/lock.json", LOCK)
    c.require(
        sources_for(root / "records/lock.json")(qm.__file__) == proof["calculator"]
        and proof["basis"] == qm.BASIS["default"]
        and c.digest(root / "evidence/points.npz") == proof["points"]
        and proof["radii"] == [1.6, 2.0],
        "Changed calculator, basis, or probes",
    )
    data = c.read(root / "evidence/predictions.json", proof["predictions"])
    rows = data["records"]
    c.require(len(rows) == 52 and len({a["uid"] for a in rows}) == 52, "Invalid scan")
    return proof, rows


def verify(path, r, d):
    with np.load(path, allow_pickle=False) as ref:
        qm_provenance.check_replay(ref, d["calculator"])
        c.require(
            str(ref["version"]) == "2.15.1"
            and int(ref["threads"]) == 1
            and str(ref["panel_hash"]) == LOCK
            and ref["dipole"].shape == (3,)
            and abs(float(ref["electrons"]) - sum(r["z"])) < 1e-6
            and all(
                np.isfinite(ref[k]).all()
                for k in ("dipole", "homo", "energy", "1.6", "2.0", "seconds")
            )
            and all(ref[k].shape == (len(r["potentials"][k][0]),) for k in ("1.6", "2.0")),
            "Invalid single-point result",
        )
        return dict(
            file=c.digest(path),
            seconds=float(ref["seconds"]),
            newton=bool(ref["newton"]),
            error=abs(float(ref["electrons"]) - sum(r["z"])),
        )


def run(a):
    d, rows = load(a.root)
    scratch = Path(os.environ["PYSCF_TMPDIR"])
    shutil.copyfile(a.root / "evidence/points.npz", scratch / "points.npz")
    c.require(c.digest(scratch / "points.npz") == d["points"], "Wrong scratch")
    folder = a.root / "qm"
    folder.mkdir(exist_ok=True)
    # Include one planar case for each composition first. A failed calculation
    # stops the run and can be resumed without changing any completed file.
    rows.sort(key=lambda r: abs(r["h"]))
    for i, r in enumerate(rows, 1):
        name = r["uid"] + "_base.npz"
        dst = folder / name
        if not dst.exists():
            print("starting", i, r["uid"])
            qm_provenance.writer(qm)
            qm.evaluate((scratch, r, 1, LOCK, d["radii"]))
            state = verify(scratch / name, r, d)
            file = folder / (name + ".partial")
            shutil.copyfile(scratch / name, file)
            c.require(c.digest(file) == state["file"], "Interrupted result")
            file.replace(dst)
        record = verify(dst, r, d)
        print("finished", i, r["uid"], round(record["seconds"], 3), flush=True)
        if i == 4:
            c.require(all(t["h"] == 0.0 for t in rows[:4]), "Planar pilot mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args())
