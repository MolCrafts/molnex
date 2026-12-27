"""Prepare predictions, immutable source rows and native verification cases."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from geometry_audit import sensitivity as s
from isolated_contact import prepare
from medium_contacts import panel
from paired_overlap import train
from split_readout import predict
from split_readout.kernel import checked

DIRECTIONS = "8ea2caedf92249b69663a49dc9b15a32dea0c0d8f5e7dc580710e426a1f1eb60"


def run(a):
    doc = panel.inputs(a.contacts)
    old = c.read(a.old / "records/native.json", prepare.NATIVE)
    signals = c.read(a.root / "records/directions.json", DIRECTIONS)
    cases = {}
    elements = set()
    axes = set()
    for part, n in train.COUNTS.items():
        raw = train.sealed(a.old, prepare.LOCK, part)
        parent, ids, _ = predict.sealed(a.history, s.LOCK, part)
        for key in ids:
            np.testing.assert_array_equal(ids[key], raw[key])
        flips = {
            x
            for r in signals["splits"][part]["near"]["direction"].values()
            for op in r.values()
            for x in op["new"]
        }
        axes.update(flips)
        for i, (index, row) in enumerate(panel.selected(doc, part, n)):
            checked(index == ids["indices"][i] and row["key"] == ids["keys"][i], "Unknown geometry")
            m = panel.pair_data(doc, index, i)
            el = tuple(
                sorted({z for key in ("left", "right") for z in doc["monomers"][m[key]]["z"]})
            )
            label = f"{part}-{index}"
            native = (el not in elements) or label in old["records"] or index in flips
            guard = label in old["records"] or index in flips
            elements.add(el)
            sel = slice(i * 3, i * 3 + 3)
            cases[label] = dict(
                elements=el,
                number=index,
                part=part,
                n=m["n"],
                molecules=m["molecules"],
                x=np.asarray(m["x"]).tolist(),
                expected=dict(
                    base=parent["j72"][sel].tolist(),
                    J=raw["contact_j"][sel].tolist(),
                    S=parent["s78"][sel].tolist(),
                    P=parent["p78"][sel].tolist(),
                ),
                native=bool(native),
                guard=bool(guard),
            )
    checked(len(cases) == 704 and len(elements) == 37, "Incomplete pair census")
    print(
        len(cases),
        sum(r["native"] for r in cases.values()),
        sum(r["guard"] for r in cases.values()),
        len(axes),
    )
    print(
        c.save(
            a.root / "evidence/requests.json",
            dict(
                program=c.digest(__file__),
                signals=DIRECTIONS,
                parent=prepare.LOCK,
                history=s.LOCK,
                native=prepare.NATIVE,
                records=cases,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "old", "history", "contacts"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
