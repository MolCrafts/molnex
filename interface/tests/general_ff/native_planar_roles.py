"""MolPy/LAMMPS readback of two-copy cross energies and forces for the physical Q probe."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import native_angle_release as runner
import native_short_range as reader
from field_response import common as c
from native_rank.validation import peak
from nonbonded.pair_export import REAL
from planar_roles import point, validate

BINARY = "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910"


def reference(x, q, r):
    # Cross terms alone. The gas profile places every pair inside 22 Å.
    n = len(q)
    v = x[:n, None, :] - x[None, n:, :]
    d = np.linalg.norm(v, axis=2)
    c.require(d.min() >= 1.4 and d.max() < 22.0, "Unsupported pair")
    u = REAL * q[:, None] * r[None, :] / d
    f = u[:, :, None] * v / d[:, :, None] ** 2
    return float(u.sum()), np.concatenate([f.sum(1), -f.sum(0)])


def case(binary, src, target, stamp, apply):
    recipe = c.read(src / "deck.json", stamp)
    c.require(
        recipe["steps"] == recipe["network_calls_per_step"] == 0
        and recipe["applied"] == apply
        and not recipe["production"]
        and set(recipe["files"]) == {"system.in", "system.data"},
        "Unverified mode",
    )
    left, right = [np.array(t["q"]) for t in recipe["molecules"].values()]
    n = len(left)
    text, proof = runner.engine_case(binary, src, target, recipe["files"], 1)
    x, f, t = reader.frames(target / "frames.dump", text, 2 * n, 0, False)
    np.testing.assert_allclose(x[0], recipe["initial"], rtol=0, atol=1.0e-12)
    energy, force = reference(x[0], left, right)
    delta = dict(
        energy=float(abs(t[0, 1] - energy)),
        force=peak(f[0] - force),
        net=peak(f[0].sum(0)),
        torque=peak(np.cross(x[0], f[0]).sum(0)),
        charge=float(max(abs(left.sum()), abs(right.sum()))),
    )
    c.require(max(delta.values()) < 1.0e-9, (src, delta))
    return (
        dict(error=delta, proof=proof, energy=float(t[0, 1])),
        f[0],
        np.concatenate([left, right]),
    )


def run(a):
    book = c.read(a.source / "record.json", a.sha)
    c.require(
        book["program"] == c.digest(validate.__file__)
        and book["module"] == c.digest(point.__file__)
        and book["source"] == point.RESULT
        and not book["unsupported"]
        and len(book["cases"]) == 50
        and c.digest(a.binary) == BINARY,
        "Unrecognized readout",
    )
    a.dest.mkdir()
    records = {}
    for label, r in book["cases"].items():
        outputs = {}
        force = {}
        q = {}
        for key in ("base", "Q", "swap"):
            name = label + "-" + key
            outputs[key], force[key], q[key] = case(
                a.binary, a.source / name, a.dest / name, r["decks"][key], key != "base"
            )
        order = np.array(r["permutation"])
        n = len(order)
        invert = np.r_[np.arange(n), n + order]
        np.testing.assert_array_equal(q["Q"][invert], q["swap"])
        swap = dict(
            energy=abs(outputs["Q"]["energy"] - outputs["swap"]["energy"]),
            force=peak(force["Q"][invert] - force["swap"]),
        )
        c.require(max(swap.values()) < 1.0e-9, "Copy mapping changed the interaction")
        records[label] = dict(
            outputs=outputs,
            swap=swap,
            charge_change=peak(q["Q"] - q["base"]),
            force_change=peak(force["Q"] - force["base"]),
        )
        if len(records) % 10 == 0:
            print(len(records), label)
    maximum = {
        k: max(o["error"][k] for r in records.values() for o in r["outputs"].values())
        for k in ("force", "energy", "net", "torque", "charge")
    }
    maximum.update(swap=max(max(v["swap"].values()) for v in records.values()))
    active = sum(
        v["charge_change"] > 1.0e-10 and v["force_change"] > 1.0e-10 for v in records.values()
    )
    c.require(active == len(records), "Dormant branch")
    print(maximum)
    print(
        c.save(
            a.root / "records/native.json",
            dict(
                source=a.sha,
                program=c.digest(__file__),
                binary=BINARY,
                records=records,
                maximum=maximum,
                groups=active,
                cases=3 * len(records),
                steps=0,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "binary", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("sha")
    run(p.parse_args())
