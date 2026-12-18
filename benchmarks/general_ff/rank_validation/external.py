"""Evaluate the official FF-26 and Pol-25 blocks on identical unscored geometries."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import official
from official_pairs import DATA

from nonbonded.identity import digest, read, save
from rank_validation import panel
from rigid_force import upstream

CATALOG = "677d6c34819b05851fc7c48f30f583bd345c1fd1eb6aa248b9bda2f5d48bf900"


def check(root, stamp):
    old = root / "base/records"
    history = read(old / "panel-official.meta.json", panel.HISTORY)
    previous = read(old / "panel-official.json", history["records"])
    current = upstream.prepare(root, "active", stamp)
    if (
        current["catalog"] != CATALOG
        or current["code"] != digest(Path(official.__file__))
        or any(
            current[k] != history[k]
            for k in ("assets", "torch", "numpy", "rdkit", "release", "commit", "code")
        )
        or panel.catalog(*panel.inputs(root)) != DATA["catalog"]
    ):
        raise ValueError("Unrecognized ByteFF release, graph set or model state")
    seen = 0
    for name, row in DATA["tables"].items():
        if any("params" not in row[k] for k in ("ff", "pol")):
            raise ValueError(("Unsupported official template", name))
        if name in previous:
            if row != previous[name]:
                raise ValueError(("Changed parameter", name))
            seen += 1
    if seen != 202:
        raise ValueError("Incomplete template cross-check")
    return seen


def evaluate(root, stamp):
    n = check(root, stamp)
    terms = []
    worst = np.zeros(7)
    rows = panel.pairs(root)
    for j, r in enumerate(rows):
        keys = [r["left"], r["right"]]
        if r["n"] != len(DATA["catalog"][keys[0]]["z"]):
            raise ValueError("Reordered cluster")
        scores, diagnostics = upstream.evaluate(keys, r["x"])
        if not np.isfinite(scores).all() or scores.shape != (3, 13):
            raise ValueError(("Invalid output", r["pair"]))
        worst = np.maximum(worst, diagnostics)
        terms.append(scores)
        if (j + 1) % 128 == 0:
            print(j + 1, flush=True)
    values = np.stack(terms)
    folder = root / "predictions"
    folder.mkdir(exist_ok=True)
    dst = folder / "byteff.npz"
    if dst.exists():
        raise FileExistsError(dst)
    np.savez(
        dst,
        keys=np.array([r["key"] for r in rows]),
        x_nearest=np.stack([r["nearest"] for r in rows]),
        ff=values[:, :, 0],
        pol=values[:, :, 1],
        f_ff=values[:, :, 7:10],
        f_pol=values[:, :, 10:],
        terms=values[:, :, 2:7],
    )
    print(
        n,
        digest(dst),
        save(
            dst.with_suffix(".json"),
            dict(
                input=panel.DESIGN,
                comparison=panel.COMPARISON,
                metadata=stamp,
                existing=n,
                pairs=len(rows),
                fields=upstream.FIELDS,
                checks=worst.tolist(),
                arrays=digest(dst),
                official=digest(Path(official.__file__)),
                source=digest(Path(__file__)),
                solver=digest(Path(upstream.__file__)),
                geometry=digest(Path(panel.__file__)),
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    evaluate(**vars(p.parse_args()))
