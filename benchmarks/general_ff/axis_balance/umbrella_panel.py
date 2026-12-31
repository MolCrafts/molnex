"""New stratified geometries for the normal and in-plane dipole response."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import reference
from axis_balance import labels, panel, response_labels, species_labels
from field_response.common import digest, require, save
from three_axis import forecast, moments
from three_axis import labels as legacy

PLAN = "8a564b82b2644e0012ee30c50610c682f6a2f1dd8720ad89a3da65a77fed7e6e"
SPECIES = ("NF3", "NCl3", "NBr3", "PF3", "PCl3", "PBr3")
SIZES = {"fit": 96, "dev": 24, "held": 40}


def sample(name, split, distorted, seen):
    n = SIZES[split]
    rng = np.random.default_rng(
        [153, SPECIES.index(name), list(SIZES).index(split), int(distorted)]
    )
    radius = panel.SPECIES[name][-1]
    edges = np.r_[
        np.linspace(0.00065, 0.08, n // 4 + 1), np.linspace(0.08, 0.48, n * 3 // 4 + 1)[1:]
    ]
    require(len(edges) == n + 1, "Wrong grid")
    for j in range(n):
        for _ in range(100):
            h = rng.uniform(edges[j], edges[j + 1]) * (-1) ** (j + list(SIZES).index(split))
            if distorted:
                az = np.deg2rad([0, 120, 240]) + rng.uniform(-0.15, 0.15, 3)
                heights = h + rng.uniform(-0.075, 0.075, 3)
                r = radius * rng.uniform(0.94, 1.06, 3)
                x = forecast.ligands(r, heights, az)
            else:
                r = radius if (j // 2) % 2 == 0 else radius * rng.uniform(0.95, 1.05)
                x = forecast.shape(r, h)
            code = panel.signature(x)
            if code not in seen:
                seen.add(code)
                yield j, x
                break
        else:
            raise ValueError("Geometry collision")


def make(root, source, response, previous, history):
    torch.set_num_threads(1)
    require(digest(root / "evidence/spec.md") == PLAN, "Changed plan")
    ref = labels.panel(source)
    recent = species_labels.panel(previous)
    _, initial = legacy.load(history)
    old = ref["rows"] + response_labels.load(response)["rows"] + recent["rows"] + initial
    rows = []
    for name in SPECIES:
        g = ref["graphs"][name]
        seen = {panel.signature(np.asarray(r["x"])) for r in old if r["band"] == name}
        n = len(seen)
        for split in SIZES:
            for distorted in (False, True):
                for j, x in sample(name, split, distorted, seen):
                    mu, _ = moments.lab(g, torch.from_numpy(x))
                    row = dict(
                        uid=f"v153_{name}_{split}_{int(distorted)}_{j:02d}",
                        band=name,
                        net=0,
                        z=g["z"],
                        x=x.tolist(),
                        split=split,
                        distorted=distorted,
                        reference=dict(q=g["q"], mu=mu.tolist()),
                    )
                    row["points"] = {str(s): len(labels.points(row, s)) for s in forecast.RADII}
                    rows.append(row)
        require(len(seen) - n == 320, "Duplicate configuration")
        print(name, len(rows), flush=True)
    require(len({r["uid"] for r in rows}) == len(rows) == 1920, "Panel coverage")
    print(
        save(
            root / "records/panel.json",
            dict(
                plan=PLAN,
                program=digest(__file__),
                previous=species_labels.PANEL,
                source=labels.PANEL,
                response=response_labels.LOCK,
                legacy=legacy.LOCK,
                reference=digest(reference.__file__),
                calculator=ref["calculator"],
                rows=rows,
            ),
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "response", "previous", "history"):
        cli.add_argument(k, type=Path)
    make(**vars(cli.parse_args()))
