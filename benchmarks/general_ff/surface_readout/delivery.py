"""Emit J-only graph decks from the cropped readouts. No grid or label is required."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response.common import require
from molecular_anchor import delivery as old
from molecular_anchor import graph
from nonbonded.identity import digest, save
from rank_coulomb import export
from surface_readout import fit, grid, linear, pairs
from symmetry_filter import delivery as earlier

PIN = "6ea4599297ec69dad951d90fc1a98f4268e60ba84a87a24f233c5b4de6749d52"
LOCK = "8d57d559a4c1967d85c3d39e9b7d2b0a10206ef60fd58c9d84bf8710aa810ec2"


def run(root, anchors, contacts, prior, weights, out):
    model, heads, stats = fit.locked(root, PIN)
    raw = pairs.locked(root, PIN, LOCK)
    doc, base = graph.frozen(contacts, prior)
    require(digest(anchors / "records/graphs.json") == fit.data.GRAPHS, "Wrong graph archive")
    out.mkdir()
    seen = {}
    cases = {k: {} for k in linear.MODES}
    worst = 0.0
    for m in linear.MODES:
        (out / m).mkdir()
    for key, parts, phase, j, perm in earlier.chosen(doc, raw, linear.MODES):
        req = old.make_inputs(doc, parts, perm)
        elements, names, _ = export.decode(req)
        loader = graph.loader(weights, elements)
        tables = {m: {} for m in linear.MODES}
        for name, (tag, x) in zip(names, parts, strict=True):
            if name not in seen:
                item = graph.encode(name, loader)
                seen[name] = {m: grid.deploy(item, stats, w)[0] for m, w in heads.items()}
            for m in linear.MODES:
                row = seen[name][m]
                tables[m][name] = row
                order = slice(None, None, -1 if perm else 1)
                for attr in ("q", "grid", "coeff"):
                    src = model["tables"][tag][m] if attr == "coeff" else base[tag]["parent"]
                    worst = max(worst, float(abs(np.asarray(src[attr])[order] - row[attr]).max()))
                require(worst < 1.0e-9, "Remap or cropped graph mismatch")
        for m in linear.MODES:
            meta = dict(
                operator=PIN,
                lock=LOCK,
                program=digest(__file__),
                phase=phase,
                index=j,
                permuted=perm,
                variant=m,
                release=False,
            )
            y = raw[phase + "_" + m][j, :4].copy()
            if perm:
                y[1:] *= -1
            cases[m][key] = earlier.write(out / m, weights, req, tables[m], key, meta, y)
            print(key, m, worst, flush=True)
    jobs = {
        m: dict(
            pin=PIN, lock=LOCK, program=digest(__file__), cases=rows, replay=worst, graphs=len(seen)
        )
        for m, rows in cases.items()
    }
    print(
        save(
            out / "inputs.json",
            dict(jobs=jobs, writer=digest(earlier.__file__), producer=digest(old.__file__)),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "anchors", "contacts", "prior", "weights", "out"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
