"""Timing and counterpoise controls, disjoint from the LJ fit and evaluation."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np

from field_response.common import digest, read, require, save


def cases():
    water = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.239987, 0.926627, 0.0]])
    accept = np.array([[0.0, 0.0, 0.0], [0.586, 0.757, 0.0], [0.586, -0.757, 0.0]])
    # This orientation belongs to the signed timing controls. It must remain
    # excluded from new draws regardless of numerical library or RNG version.
    rot = np.array(
        [
            [-0.45792101032728727, 0.636863783160741, -0.6202522631954076],
            [-0.11457156921234896, -0.7341619468070034, -0.6692380677970813],
            [-0.8815790967514239, -0.2353948970533123, 0.4091546634369504],
        ]
    )
    for tag, separation, flip, matrix in (
        ("water", 2.91, False, np.eye(3)),
        ("swap", 2.91, True, np.eye(3)),
        ("rotation", 2.91, False, rot),
        ("tail", 16.0, False, np.eye(3)),
    ):
        right = mp.op.transform_points(accept, np.eye(3), [separation, 0.02, 0.09])
        x = np.vstack((right, water) if flip else (water, right))
        yield (
            tag,
            dict(
                n=3,
                z=[8, 1, 1] * 2,
                xyz=mp.op.transform_points(x, matrix.T, np.zeros(3)).tolist(),
            ),
            tag != "swap",
        )
    # Symmetric silane and methane at a non-axis-aligned approach.
    directions = np.array([[1, 1, 1], [1, -1, -1], [-1, -1, 1], [-1, 1, -1]]) / np.sqrt(3.0)
    x = np.vstack((np.zeros(3), directions * 1.48))
    y = np.vstack(
        (np.zeros(3), mp.op.transform_points(directions, rot.T, np.zeros(3)) * 1.09)
    ) + [4.49, 0.45, -0.27]
    yield (
        "silane",
        dict(n=5, z=[14, 1, 1, 1, 1, 6, 1, 1, 1, 1], xyz=np.vstack((x, y)).tolist()),
        True,
    )


def run(a, ref):
    calc = ref.identity(a.basis, a.level)
    require(digest(a.root / "evidence/spec.md") == ref.SPEC, "Changed definition")
    report = {}
    for tag, row, share in cases():
        if tag not in a.cases:
            continue
        proof = dict(program=digest(__file__), calculator=calc, name=tag, molecule=row)
        path = a.root / "records" / f"pilot-{a.basis}-{a.level}-{tag}.json"
        if not path.exists():
            result = ref.compute(row, a.basis, a.level, share=share, progress=True)
            save(path, dict(proof=proof, result=result))
        item = read(path)
        require(item["proof"] == proof, "Different control input")
        r = item["result"]
        report[tag] = r
        print(
            tag,
            r["base"],
            r["d3"],
            r["total"],
            round(r["seconds"], 2),
            digest(path),
            flush=True,
        )
    require(set(a.cases) == set(report), "Invalid case")
    if "water" in report:
        y = report["water"]
        require(-7 < y["total"] < -3.0, "Water dimer magnitude")
        for label, tol in (("swap", 1e-6), ("rotation", 0.05)):
            if label in report:
                d = report[label]
                require(
                    abs(y["total"] - d["total"]) < tol and abs(y["d3"] - d["d3"]) < 1e-9,
                    "Example mismatch",
                )
    if "tail" in report:
        require(abs(report["tail"]["total"]) < 0.05, "Unexpected long-range energy")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--basis", default="def2-tzvpd")
    p.add_argument("--level", type=int, default=2)
    p.add_argument("cases", nargs="+")
    a = p.parse_args()
    with tempfile.TemporaryDirectory(dir=a.work) as tmp:
        os.environ["PYSCF_TMPDIR"] = tmp
        from bonded_profiles import contact_reference

        run(a, contact_reference)
