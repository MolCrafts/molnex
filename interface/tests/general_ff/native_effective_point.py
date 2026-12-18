"""Verify effective static charges with MolPy, unmodified LAMMPS, and finite differences."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import native_compact_response as small
from effective_point import effective, stage
from field_response import common as c
from native_rank.validation import peak
from permanent_export import topology

SNAPSHOT = "810c5c7eea1d109c523c0c1014318be62eada6ca7e2368eb098497ce2d8be797"
STEP = 0.0001


def run(a):
    proof = c.read(a.snapshot, SNAPSHOT)
    base = a.kit / "examples"
    root = base / stage.DEMO
    table = root / "table"
    poses = topology.load(base / "poses.json")
    c.require(
        c.digest(a.engine) == small.STOCK
        and c.digest(table / "parameters.json") == proof["example"]["table"]
        and c.digest(effective.__file__) == proof["contents"]["src/effective_point/effective.py"]
        and c.digest(base / "poses.json") == proof["contents"]["examples/poses.json"],
        "Changed program or fixture",
    )
    a.dest.mkdir(parents=True)
    results = []
    check = small.test.parent.check

    def one(request):
        case = a.dest / f"case-{len(results):03d}"
        rows, xyz, files = effective.inputs(table, request, on=False)
        if not results:
            c.require(
                set(files) == set(proof["example"]["inputs"])
                and all(
                    (root / "off" / k).read_text() == s
                    and c.digest(root / "off" / k) == proof["example"]["inputs"][k]
                    for k, s in files.items()
                ),
                "Wrong deck",
            )
        errors, log = small.point(a.engine, case, rows, xyz, files)
        out = case / "output"
        n = sum(map(len, xyz))
        _, force, thermo = check.reader.frames(
            out / "frames.dump", (out / "log.lammps").read_text(), n, 0, False
        )
        energy = float(thermo[0, 1])
        results.append(dict(energy=energy, errors=errors, peak_force=peak(force[0]), log=log))
        return energy, force[0]

    e0, f0 = one(poses)
    deviations = []
    offset = 0
    for i, frame in enumerate(poses["instances"]):
        for idx, row in enumerate(frame["atoms"]):
            for j in range(3):
                pair = []
                for direction in (-1, 1):
                    request = copy.deepcopy(poses)
                    request["instances"][i]["atoms"][idx][j + 2] += direction * STEP
                    e, _ = one(request)
                    pair.append(e)
                gradient = (pair[1] - pair[0]) / (2 * STEP)
                deviations.append(float(abs(gradient + f0[offset + row[0] - 1, j])))
        offset += len(frame["atoms"])
        print(i, len(results), max(deviations), flush=True)
    maxima = {k: max(r["errors"][k] for r in results) for k in results[0]["errors"]}
    c.require(
        len(results) == 2 * f0.size + 1 == 229
        and max(maxima.values()) < 1.0e-9
        and max(deviations) < 1.0e-6,
        "Point charge energy or forces changed",
    )
    summary = dict(
        energy=e0,
        peak_force=peak(f0),
        errors=maxima,
        derivative=max(deviations),
        step=STEP,
        frames=len(results),
        components=f0.size,
        stock=small.STOCK,
    )
    print(summary, flush=True)
    print(
        c.save(
            a.dest / "summary.json",
            dict(
                program=c.digest(__file__),
                engine=c.digest(small.__file__),
                snapshot=SNAPSHOT,
                summary=summary,
                records=results,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "snapshot", "engine", "dest"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
