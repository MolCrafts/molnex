"""Verify compact archives and no-network native LAMMPS records, including stock point charges."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import native_deformation_work as test
from compact_response import examples, export, subset
from field_response import common as c
from native_rank.validation import peak
from nonbonded.pair_export import REAL
from permanent_export import topology

PROOF = "c7f78406bdc16eccf3e8a6c72497e6ba31af9ccf86cf7b0260f11d0180fbd438"
STOCK = "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910"


def point(exe, path, rows, xyz, files):
    check = test.parent.check
    path.mkdir()
    dst = path / "output"
    hashes = check.write(path / "input", files)
    text, report = check.runner.engine_case(exe, path / "input", dst, hashes, 1)
    pos = np.concatenate(xyz)
    x, f, t = check.reader.frames(dst / "frames.dump", text, len(pos), 0, False)
    np.testing.assert_allclose(x[0], pos, rtol=0, atol=1.0e-11)
    owner = np.repeat(np.arange(len(rows)), list(map(len, xyz)))
    q = np.concatenate([r["q"] for r in rows])
    i, j = np.nonzero(np.triu(owner[:, None] != owner[None], 1))
    r = pos[i] - pos[j]
    radius = np.linalg.norm(r, axis=1)
    v = REAL * q[i] * q[j] / radius
    df = (v / radius**2)[:, None] * r
    ref = np.zeros_like(pos)
    np.add.at(ref, i, df)
    np.add.at(ref, j, -df)
    return dict(
        energy=float(abs(v.sum() - t[0, 1])), force=peak(f[0] - ref), net=peak(f[0].sum(0))
    ), report


def run(a):
    exe, _ = test.mode.verified(a.build, a.example)
    c.require(c.digest(a.stock) == STOCK, "Use the unmodified point-charge build")
    config = c.read(a.demo / "examples.json", PROOF)
    c.require(
        config["program"] == c.digest(examples.__file__)
        and config["export"] == c.digest(export.__file__)
        and config["subset"] == c.digest(subset.__file__),
        "Changed reader",
    )
    data = c.read(a.example / "poses.json")
    a.dest.mkdir(parents=True)
    results = {}
    for name, r in config["entries"].items():
        folder = a.demo / name
        top = topology.decode(topology.load(folder / "topology.json"))
        model, w, meta = subset.load(folder / "subset.pt", r["archive"])
        restored = export.generate(top, model, w, meta)
        c.require(
            restored == c.read(folder / "table/parameters.json", r["table"]),
            "Non-replayable compact weights",
        )
        del model, w
        for kind, files in r["decks"].items():
            rows, params, xyz, deck = export.inputs(folder / "table", data, on=kind == "on")
            for k, v in files.items():
                c.require(
                    c.digest(folder / kind / k) == v and (folder / kind / k).read_text() == deck[k],
                    "Changed deck",
                )
            label = name + "-" + kind
            path = a.dest / label
            if top.rank == 0:
                errors, receipt = point(a.stock, path, rows, xyz, deck)
                n = 1
            else:
                poses, op, perm, base = test.frames(rows, xyz, False)
                raw, receipt = test.parent.native(exe, path, deck, poses)
                errors = test.compare(rows, params, raw, op, perm, base)
                n = len(poses)
            print(label, n, max(errors.values()), flush=True)
            c.require(
                errors["energy"] < 1.0e-7
                and errors["force"] < 1.0e-6
                and max(errors.values()) < 1.0e-5,
                "Derivative or energy mismatch",
            )
            results[label] = dict(frames=n, errors=errors, receipt=receipt)
    print(
        c.save(
            a.dest / "proof.json",
            dict(
                archive=PROOF,
                program=c.digest(__file__),
                engine=test.mode.BINARY,
                stock=STOCK,
                checks=results,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("build", "example", "demo", "stock", "dest"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
