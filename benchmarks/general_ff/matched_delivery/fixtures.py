"""Bind the exported examples to 95 and 29 element sets to the fixed development split."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from coupled_fit import profiles
from medium_contacts import panel
from native_release import finite
from nonbonded.identity import digest, read, save
from offline import matched
from split_readout import predict
from split_readout.kernel import checked

LOCK = "6e356ca41ccc7203109cc06823e2e1a9cc6b2774f252fd64e1c3bea563d9e81e"
EXAMPLES = "15bae10ae4ce5ac1534a21869b0a85b632fd08bd9c60911c96ba21813f3ad2a7"
CASES = ("abc", "remap", "www", "bw")


def molecules(row):
    x = row["x"][0]
    return [
        dict(smiles=s, xyz=q.tolist())
        for s, q in zip(row["molecules"], (x[: row["n"]], x[row["n"] :]), strict=True)
    ]


def collect(a):
    checked(digest(a.root / "evidence/spec.md") == matched.SPEC, "Invalid plan")
    proof = read(a.demo / "records/full.json", EXAMPLES)
    examples = {}
    for case in CASES:
        folder = a.examples / ("P-" + case)
        req = read(folder / "request.json")
        info = read(folder / "input/inference.json", proof["records"]["P"][case]["inference"])
        checked(req == read(folder / "input/request.json", info["request"]), "Mismatched example")
        examples[case] = dict(molecules=req["molecules"])
    pred, ids, _ = predict.sealed(a.inputs, LOCK, "dev")
    doc = panel.inputs(a.contacts)
    groups = {}
    for j, (index, r) in enumerate(panel.selected(doc, "dev", 320)):
        checked(
            ids["keys"][j] == r["key"] and ids["indices"][j] == index, "Reordered development set"
        )
        z = tuple(sorted({e for side in ("left", "right") for e in doc["monomers"][r[side]]["z"]}))
        groups.setdefault(z, []).append((index, j))
    checked(len(groups) == 29, "Element set count")
    config = SimpleNamespace(
        weights=a.weights,
        root=a.joint,
        static=a.static,
        mode="joint",
        release=matched.PARENT,
        fitted=matched.SIGNED,
    )
    gen = profiles.Generator(config, sorted({z for group in groups for z in group}))
    for i, (z, rows) in enumerate(sorted(groups.items())):
        index, j = min(rows)
        data = panel.pair_data(doc, index, j)
        pair = molecules(data)
        old = {}
        for label, mode in (("S", "static"), ("P", "mutual")):
            items = finite.decode(
                dict(mode=mode, molecules=pair, profile="gas16", steps=0), dinitrogen=True
            )
            old[label] = gen.tables(items, mode)
        examples[f"dev{i:02d}"] = dict(
            index=index,
            order=j,
            elements=list(z),
            molecules=pair,
            legacy=old,
            expected={
                k: pred[q][3 * j].tolist() for k, q in (("J", "j72"), ("S", "s78"), ("P", "p78"))
            },
        )
        print(i, z, index, flush=True)
    path = a.root / "records/fixtures.json"
    checked(not path.exists(), "Archived samples")
    print(
        save(
            path,
            dict(
                spec=matched.SPEC,
                program=digest(__file__),
                native=EXAMPLES,
                definition=LOCK,
                cases=examples,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "demo", "examples", "inputs", "contacts", "weights", "joint", "static"):
        p.add_argument(k, type=Path)
    collect(p.parse_args())
