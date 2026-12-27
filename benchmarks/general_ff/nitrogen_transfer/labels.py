"""Independent single-point PBE0 labels with fixed inputs and resumable, disjoint slices."""

from __future__ import annotations

import argparse
import os
import resource
import shutil
from pathlib import Path

import numpy as np

import qm_provenance
import reference
from field_response import common as c
from recorded_sources import sources_for
from transfer import challenge_qm as qm

PREDICTIONS = "96d2e7e7cc4b6ef761205b858d19dba9536424d5a81db570cc4a97af65d02025"


def load(root):
    d = c.read(root / "records/lock.json", PREDICTIONS)
    path = root / "predictions"
    c.require(
        d["calculator"] == sources_for(root / "records/lock.json")(qm.__file__)
        and d["reader"] == sources_for(root / "records/lock.json")(reference.__file__)
        and d["basis"] == qm.BASIS["default"]
        and d["method"] == "density-fitted RKS PBE0"
        and d["grid"] == 4
        and c.digest(path / "points.npz") == d["grids"]
        and d["radii"] == [1.6, 2.0],
        "Incorrect calculator",
    )
    rows = c.read(path / "records.json", d["predictions"])["rows"]
    c.require(len(rows) == len({r["uid"] for r in rows}) == d["cases"], "Repeated calculation")
    return d, rows


def verify(path, r, info):
    count = sum(r["z"])
    with np.load(path, allow_pickle=False) as result:
        qm_provenance.check_replay(result, info["calculator"])
        c.require(
            str(result["panel_hash"]) == PREDICTIONS
            and str(result["version"]) == "2.15.1"
            and int(result["threads"]) == 1
            and abs(float(result["electrons"]) - count) < 1.0e-6
            and np.isfinite(result["dipole"]).all()
            and result["dipole"].shape == (3,)
            and np.isfinite(result["energy"])
            and np.isfinite(result["homo"])
            and int(result["nao"]) > 0
            and all(
                result[str(k)].shape == (len(r["potentials"][str(k)][0]),)
                and np.isfinite(result[str(k)]).all()
                for k in info["radii"]
            ),
            "Inconsistent QM output",
        )
        return dict(
            file=c.digest(path),
            nao=int(result["nao"]),
            elapsed=float(result["seconds"]),
            newton=bool(result["newton"]),
            electrons_error=abs(float(result["electrons"]) - count),
            version=str(result["version"]),
        )


def parts(items, n):
    work = [[] for _ in range(n)]
    counts = [0] * n

    def cost(r):
        return sum(10 if z == 1 else 36 if z < 10 else 48 for z in r["z"]) ** 3

    for r in sorted(items, key=lambda r: -cost(r)):
        j = counts.index(min(counts))
        work[j].append(r)
        counts[j] += cost(r)
    return work


def samples(data, meta):
    return sorted([r for r in data if r["uid"] in meta["pilot"].values()], key=lambda r: r["band"])


def run(a):
    info, rows = load(a.root)
    if a.receipt is None:
        cases = samples(rows, info)
        c.require(len(cases) == a.parts == 3, "Three calibration cases")
    else:
        g = c.read(a.root / "records/pilot.json", a.receipt)
        c.require(
            g["source"] == PREDICTIONS
            and g["program"] == sources_for(a.root / "records/pilot.json")(__file__)
            and g["count"] == 3
            and g["good"]
            and 0 < a.parts <= 8,
            "Unverified calibration",
        )
        cases = [r for r in rows if r["uid"] not in info["pilot"].values()]
    c.require(0 <= a.part < a.parts, "Wrong slice")
    todo = parts(cases, a.parts)[a.part]
    target = a.root / "qm"
    target.mkdir(exist_ok=True)
    temp = Path(os.environ["PYSCF_TMPDIR"])
    shutil.copyfile(a.root / "predictions/points.npz", temp / "points.npz")
    c.require(c.digest(temp / "points.npz") == info["grids"], "Changed grid")
    print("cases", len(todo))
    for j, r in enumerate(todo, 1):
        uid = r["uid"]
        name = uid + "_base.npz"
        if not (target / name).exists():
            print("starting", j, r["band"], r["view"], len(r["z"]), flush=True)
            qm_provenance.writer(qm)
            qm.evaluate((temp, r, 1, PREDICTIONS, info["radii"]))
            record = verify(temp / name, r, info)
            staging = target / (name + ".partial")
            shutil.copyfile(temp / name, staging)
            c.require(c.digest(staging) == record["file"], "Interrupted output")
            staging.replace(target / name)
        receipt = verify(target / name, r, info)
        print(
            "finished",
            j,
            len(todo),
            r["band"],
            r["view"],
            receipt["nao"],
            round(receipt["elapsed"], 2),
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", type=int)
    p.add_argument("part", type=int)
    p.add_argument("--receipt")
    run(p.parse_args())
