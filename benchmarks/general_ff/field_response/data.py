"""Collect one reference geometry per chemical graph without any three-body labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from chemistry import mapped_mol
from field_response import common as c
from nonbonded.induction import ELEMENT

NATIVE = "4c167c9312ea004db87351c7a957cea06d6d67829ed4bb7a71e8be8e9ee86114"


def canonical(s):
    return mp.io.smiles.write_smiles(
        mp.perceive.remove_hydrogens(mapped_mol(s)),
        canonical=True,
        hydrogens="organic_subset",
        include_stereo=True,
    )


def mapping(s, other):
    # For every index of the new template return its index in the first template.
    a, b = mapped_mol(s), mapped_mol(other)
    m = chemistry.correspondence(b, a)
    n = b.n_atoms
    c.require(
        n == a.n_atoms and sorted(m) == list(range(n)) and a.n_bonds == b.n_bonds,
        "No graph bijection",
    )
    left = mp.core.AtomPartition(mp.perceive.perceive_symmetry_classes(a))
    right = mp.core.AtomPartition(mp.perceive.perceive_symmetry_classes(b))
    np.testing.assert_array_equal(left.averaging_matrix()[np.ix_(m, m)], right.averaging_matrix())
    c.require(
        np.array_equal(a.atomic_numbers()[list(m)], b.atomic_numbers())
        and np.array_equal(a.formal_charges()[list(m)], b.formal_charges()),
        "Site mismatch",
    )
    return list(m)


def run(root, source, folder):
    c.require(c.digest(root / "evidence/spec.md") == c.SPEC, "Protocol mismatch")
    record = c.read(source / "records/native-full.json", NATIVE)
    keys = {}
    rows = []
    lookup = {}
    for tag, case in sorted(record["cases"].items()):
        src = folder / tag / "abc/input"
        proof = case["parts"]["abc"]["inference"]
        data = c.read(src / "inference.json", proof)
        prm = c.read(
            src / "parameters.json", c.read(src / "deck.json", data["deck"])["parameters"]
        )
        start = 0
        for name, t in prm["molecules"].items():
            s = t["smiles"]
            n = len(t["z"])
            x = np.array(prm["initial"][start : start + n])
            start += n
            key = canonical(s)
            if key not in keys:
                groups = mp.core.AtomPartition(mp.perceive.perceive_symmetry_classes(mapped_mol(s)))
                ids = groups.indices
                alpha = np.asarray(t["alpha"])
                c.require(
                    all(np.ptp(alpha[ids == i]) < 1.0e-11 for i in range(groups.n_classes)),
                    "Untied alpha",
                )
                k = len(rows)
                keys[key] = k
                rows.append(
                    dict(
                        index=k,
                        smiles=s,
                        key=key,
                        z=t["z"],
                        xyz=(mp.op.center_points(x)[0]).tolist(),
                        group=ids.tolist(),
                        r1=t["alpha"],
                        element=[ELEMENT[z] for z in t["z"]],
                        source=[tag, name],
                    )
                )
            parent = rows[keys[key]]
            m = mapping(parent["smiles"], s)
            np.testing.assert_array_equal(np.asarray(parent["z"])[m], t["z"])
            np.testing.assert_allclose(
                np.asarray(parent["r1"])[m], t["alpha"], rtol=0, atol=1e-11
            )
            value = dict(index=keys[key], to_parent=m)
            c.require(lookup.setdefault(s, value) == value, "Changing graph map")
        c.require(start == len(prm["initial"]), "Incomplete cluster")
    c.require(
        len(keys) == 24
        and len(lookup) == 30
        and rows[0]["key"] == "O"
        and rows[1]["key"] == "C=O",
        "Unexpected panel",
    )
    print([(r["index"], len(r["z"]), max(r["group"]) + 1) for r in rows])
    print(
        c.save(
            root / "evidence/graphs.json",
            dict(
                spec=c.SPEC,
                source=NATIVE,
                program=c.digest(__file__),
                common=c.digest(c.__file__),
                records=rows,
                maps=lookup,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "folder"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
