"""Rank needed to retain calibrated output energy, measured before the residual add."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from compression import activations as act
from compression import prune
from field_response.common import require
from nonbonded.identity import digest, read, save
from permanent_export.topology import R1

GRAM = "ffe9786dc680fb3cb24fb9f7a222b04ad5f356c6244c588a04a873180e3e06e4"


def gram(root):
    header = read(root / "records/gram.json", GRAM)
    path = root / "records/gram.npz"
    require(
        header["model"] == R1
        and header["source"] == digest(act.__file__)
        and header["arrays"] == digest(path),
        "Gram mismatch",
    )
    return header["counts"], np.load(path, allow_pickle=False)


def spectrum(root, base):
    m = act.model(base)
    counts, items = gram(root)
    records = {}
    with items as a:
        for i, l in enumerate(m.backbone.layers):
            for j, z in enumerate(m.elements):
                key = f"layer{i}_z{z}"
                u = l.element.up[j].numpy()
                d = l.element.down[j].numpy()
                g = a[key + "_gram"] / counts[key]
                y = d.T @ g @ d
                traces = [np.trace(v) for v in [u.T @ u, d @ d.T, g, y]]
                records[key] = dict(
                    up=prune.widths(u.T @ u).tolist(),
                    down=prune.widths(d @ d.T).tolist(),
                    activation=prune.widths(g).tolist(),
                    output=prune.widths(y).tolist(),
                    traces=traces,
                )
            print(i, [records[f"layer{i}_z{z}"]["output"][1] for z in m.elements], flush=True)
    print(
        save(
            root / "records/spectrum.json",
            dict(gram=GRAM, model=R1, code=digest(__file__), records=records),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    o = p.parse_args()
    spectrum(o.root, o.base)
