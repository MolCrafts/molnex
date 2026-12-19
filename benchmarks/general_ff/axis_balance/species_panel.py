"""A new geometry split for four species-specific fits and eight independent checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import reference
from axis_balance import labels, panel, response_labels
from field_response.common import digest, require, save
from three_axis import forecast, moments
from three_axis import labels as legacy

SPEC = "69bc2ce0d908b12de33f46ac74f18f77c9b60a70520f2e686a8e96697929cc17"
TRAIN = ("NF3", "PF3", "PCl3", "NBr3")
SIZES = {"fit": 24, "dev": 8, "held": 16}


def samples(name, split, distorted):
    n = SIZES[split]
    rng = np.random.default_rng(
        [151, list(panel.SPECIES).index(name), list(SIZES).index(split), int(distorted)]
    )
    r0 = panel.SPECIES[name][-1]
    edges = np.concatenate(([0.00065, 0.002, 0.016], np.linspace(0.016, 0.48, n - 1)[1:]))
    for j, h in enumerate(rng.uniform(edges[:-1], edges[1:])):
        h *= (-1) ** (j + list(SIZES).index(split))
        if not distorted:
            r = r0 if j % 2 == 1 else r0 * rng.uniform(0.95, 1.05)
            x = forecast.shape(r, h)
        else:
            t = np.deg2rad([0, 120, 240]) + rng.uniform(-0.15, 0.15, 3)
            z = h + rng.uniform(-0.075, 0.075, 3)
            b = r0 * rng.uniform(0.94, 1.06, 3)
            x = forecast.ligands(b, z, t)
        yield j, x


def make(root, source, response, history):
    torch.set_num_threads(1)
    require(digest(root / "evidence/spec.md") == SPEC, "Panel plan")
    old = labels.panel(source)
    extra = response_labels.load(response)
    _, first = legacy.load(history)
    rows = []
    for name, g in sorted(old["graphs"].items()):
        seen = {
            panel.signature(np.asarray(r["x"]))
            for r in old["rows"] + extra["rows"] + first
            if r["band"] == name
        }
        for split in SIZES if name in TRAIN else ("held",):
            for distorted in (False, True):
                for i, x in samples(name, split, distorted):
                    sign = panel.signature(x)
                    require(sign not in seen, "Repeated geometry")
                    seen.add(sign)
                    mu, _ = moments.lab(g, torch.from_numpy(x))
                    row = dict(
                        uid=f"v151_{name}_{split}_{int(distorted)}_{i:02d}",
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
    require(len({r["uid"] for r in rows}) == len(rows) == 512, "Panel size")
    print(
        save(
            root / "records/panel.json",
            dict(
                program=digest(__file__),
                spec=SPEC,
                choice=digest(root / "evidence/choice.md"),
                panel=labels.PANEL,
                old=response_labels.LOCK,
                legacy=legacy.LOCK,
                reference=digest(reference.__file__),
                calculator=old["calculator"],
                rows=rows,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "response", "history"):
        parser.add_argument(k, type=Path)
    make(**vars(parser.parse_args()))
