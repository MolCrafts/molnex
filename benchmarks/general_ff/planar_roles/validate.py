"""Recompile the supervised Q head with physical element slices, preserving copy identities."""

from __future__ import annotations

import argparse
import tempfile
from collections import defaultdict
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from chemistry import mapped_mol
from field_response import common as c
from planar_roles import encode, linear, point, roles, score
from reference import ELEMENTS


def reverse(smiles):
    mol = mapped_mol(smiles)
    n = mol.n_atoms
    mp.core.AtomMap.from_rows(range(n - 1, -1, -1)).assign(mol)
    return mp.io.smiles.write_smiles(
        mol, canonical=False, hydrogens="explicit_all", include_stereo=True
    )


def copies(row):
    x = np.array(row["x"])
    axis = np.linalg.svd(x, full_matrices=False)[2][-1]
    y = x + (np.ptp(x @ axis) + 2.85) * axis
    p = np.arange(len(x))
    for i, j in row["install"]:
        p[[i, j]] = p[[j, i]]
    return x, y, p


def match(template, ref, x, y, perm, rng):
    q = np.array(point.place(template, x)["q"])
    err = dict(reproduce=float(np.max(abs(q - ref))), net=float(abs(q.sum())))
    old = point.place(template, y)
    changed = point.place(template, y[perm])
    err["exchange"] = float(np.max(abs(np.asarray(old["q"])[perm] - changed["q"])))
    u = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    for k, coords in (("rotation", x @ u), ("mirror", -x @ u), ("offset", x + 3.57)):
        est = point.place(template, coords)
        err[k] = float(np.max(abs(q - est["q"])))
    accepted = 1
    try:
        check = point.place(template, x + rng.uniform(-1.0e-3, 1.0e-3, x.shape))
        np.testing.assert_array_equal(q, check["q"])
    except ValueError as exc:
        if str(exc) != "Undefined planar orientation":
            raise
        accepted = 0
    c.require(max(err.values()) < 1.0e-9, err)
    return err, accepted


def run(a):
    torch.set_num_threads(1)
    rng = np.random.default_rng(72116)
    rows = encode.inputs(a.root, a.work / "raw2v1", 2)
    full, _ = linear.evidence(a.root, 2)
    folder = a.work / "enc2v1/frozen.npz"
    c.require(c.digest(folder) == full["sha"], "Changed graph cache")
    w = score.sealed(a.root)
    sets = defaultdict(list)
    with np.load(folder, allow_pickle=False) as d:
        physical = d["physical"]
        features = d["features"]
    i = j = 0
    for row in rows:
        n = len(row["z"])
        m = len(row["roles"])
        kind = row["group_kind"]
        if kind in linear.TASKS:
            delta = linear.amplitudes(features[j : j + m], w[linear.TASKS.index(kind)])[:, 0]
            q = physical[i : i + n] + roles.changes(n, row["install"], delta)
            sets[(kind, tuple(sorted(set(row["z"]))))].append((row, q))
        i += n
        j += m
    a.dest.mkdir()
    cases = {}
    receipts = []
    errors = []
    rejected = absent = 0
    for (kind, el), items in sorted(sets.items()):
        label = kind + "-" + "-".join(str(z) for z in el)
        supported = set(el) <= set(ELEMENTS)
        with tempfile.TemporaryDirectory(dir=a.dest) as tmp:
            subset = Path(tmp) / "weights"
            proof = point.subset(a.root, a.weights, list(el), kind, subset)
            compiler = point.Probe(subset, proof)
            made = False
            for row, ref in sorted(items, key=lambda kv: (len(kv[0]["z"]), kv[0]["uid"])):
                x, y, p = copies(row)
                template = compiler.template(row["smiles"])
                error, good = match(template, ref, x, y, p, rng)
                rejected += 1 - good
                if not made:
                    remap = compiler.template(reverse(row["smiles"]))
                    back = point.place(remap, x[::-1])
                    error["remap"] = float(np.max(abs(np.array(back["q"])[::-1] - ref)))
                    c.require(error["remap"] < 1.0e-9, ("Graph reordering", label, error))
                if not made and supported:
                    finite = point.finite
                    try:
                        finite.check_distances(np.concatenate((x, y)), 22.0)
                    except ValueError:
                        errors.append(error)
                        continue
                    decks = {}
                    for name, second, apply in (
                        ("base", y, False),
                        ("Q", y, True),
                        ("swap", y[p], True),
                    ):
                        path = a.dest / (label + "-" + name)
                        record = point.deck(template, x, second, path, apply)
                        decks[name] = c.save(path / "deck.json", record)
                    cases[label] = dict(
                        kind=kind, uid=row["uid"], subset=proof, permutation=p.tolist(), decks=decks
                    )
                    made = True
                errors.append(error)
                if not supported:
                    made = True
            absent += int(not supported)
            c.require(made, ("No valid small example", label))
            receipts.append(
                dict(
                    label=label,
                    graphs=len(items),
                    retained=compiler.info["retained"],
                    engine=supported,
                )
            )
            print(label, len(items), supported)
    maxima = {
        k: max(e.get(k, 0.0) for e in errors)
        for k in ("reproduce", "net", "rotation", "mirror", "exchange", "offset", "remap")
    }
    c.require(
        len(errors) == 817 and len(sets) == 50 and not absent and len(cases) == len(sets),
        "Incomplete held check",
    )
    report = dict(
        program=c.digest(__file__),
        module=c.digest(point.__file__),
        source=point.RESULT,
        graphs=len(errors),
        perturbed_rejected=rejected,
        sets=receipts,
        unsupported=absent,
        cases=cases,
        maximum=maxima,
    )
    print(maxima, rejected, absent)
    print(c.save(a.dest / "record.json", report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work", "weights", "dest"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
