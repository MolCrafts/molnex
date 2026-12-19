"""Seal the static predictions and their table-level native checks before any labels."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from spherical import cross_distances

from cloud_fit import sites
from fixed_fit.contract import digest, read, require, save
from medium import shards
from medium_contacts import panel
from medium_coulomb import ledger
from medium_fit import reference as medium
from native_rank.validation import LIMITS
from rank_coulomb import control, freeze, physics, selection
from reference import ELEMENTS

CONTROLS = "3431d851c2c74db1e1e861b87f3efc5cead5135dfc0065ec080531d6833addab"
BRANCHES = tuple(selection.branch(r, g) for r in range(3) for g in ("old", "joint"))
MODELS = (*control.METHODS, *BRANCHES)
NATIVE = (*control.METHODS[:3], *BRANCHES)


def original(root, large, contacts):
    doc, rows, ids = medium.roster(large, contacts, "confirm")
    roster = control.orientations(doc, rows, ids)
    path = root / "records/control.npz"
    meta = read(path.with_suffix(".json"), CONTROLS)
    require(
        meta["protocol"] == selection.SPEC == digest(root / "evidence/training.md")
        and meta["arrays"] == digest(path)
        and meta["design"] == panel.DESIGN
        and meta["program"] == digest(Path(control.__file__))
        and meta["indices"] == [i for i, _ in rows]
        and meta["graphs"] == ids
        and meta["orientations"] == roster
        and meta["pairs"] == [r["pair"] for i, r in rows]
        and meta["keys"] == [r["key"] for i, r in rows]
        and meta["rank_error"] < 2e-7
        and meta["site_error"] < 1.0e-10
        and tuple(meta["methods"]) == control.METHODS,
        "Wrong controls",
    )
    with np.load(path, allow_pickle=False) as f:
        base = dict(f)
    return doc, rows, ids, meta, base


def verified(root, weights, stamp):
    require(
        len(stamp) == 64 and stamp == selection.SIGNED == digest(weights / "72A/manifest.json"),
        "Use the frozen readouts",
    )
    meta = read(root / "release/manifest.json", stamp)
    require(
        digest(root / "evidence/freeze.md") == meta["freeze"]
        and meta["protocol"] == selection.SPEC,
        "Missing manual freeze",
    )
    trained, choices, origin = freeze.verify(root, meta["replay"])
    require(
        set(choices) == set(BRANCHES) and meta["choice"] == choices and meta["origin"] == origin,
        "Only locked arms",
    )
    for name, arm in choices.items():
        np.testing.assert_array_equal(trained[arm]["weights"], freeze.recover(root, name, stamp))
    return meta


def compare(row, direct):
    for k in ("z", "smiles", "net", "recipe"):
        require(row.get(k) == direct.get(k), "Graph identity or axis recipe")
    error = 0.0
    for k in ("q", "core", "grid", "coeff"):
        x, y = (np.asarray(a.get(k, [0.0])) for a in (row, direct))
        require(x.shape == y.shape and np.isfinite([x, y]).all(), "Incorrect table size")
        error = max(error, float(abs(x - y).max()))
    require(error < 1.0e-10, ("Full and sliced predictions differ", error))
    return error


def inspect(root, large, contacts, weights, stamp):
    torch.set_num_threads(1)
    doc, rows, ids, base, originals = original(root, large, contacts)
    signed = verified(root, weights, stamp)
    elements = sorted({z for k in ids for z in doc["monomers"][k]["z"]})
    union = {}
    net, _ = shards.load(weights / "b8m", ELEMENTS, "joint", expected_hash=selection.base.R1)
    with np.load(root / "release/projection.npz", allow_pickle=False) as f:
        transform = dict(f)
    for name in ids:
        s = doc["monomers"][name]["smiles"]
        union[name] = physics.encode(s, net, transform)
    values = [originals["energy"]]
    mu = [originals["moment"]]
    plans = {}
    worst = 0.0
    for name in BRANCHES:
        key, group = name.split("_")
        rank = int(key[1])
        plan = selection.plan(weights, elements, rank, group)
        require(plan["arm"] == signed["choice"][name], "Wrong slice")
        view = selection.load(weights, plan)
        w = freeze.recover(root, name, stamp)
        profiles = {}
        moments = []
        for k, uid in zip(ids, base["orientations"], strict=True):
            s = doc["monomers"][k]["smiles"]
            table = selection.predict(s, view)
            site, (h, f) = union[k]
            q, b = sites.correct(h, f, w, False)
            worst = max(worst, compare(table, control.trim(site, rank, q, b)))
            profiles[k] = table
            moments.append(control.moment(table, np.asarray(doc["orientations"][uid]["x"])))
        terms = []
        for _, r in rows:
            a, b = profiles[r["left"]], profiles[r["right"]]
            x = panel.cartesian(doc, r, True)
            terms.append(control.energy(a, b, x, cross_distances(x, len(a["z"]))))
        values.append(np.concatenate(terms)[:, None])
        mu.append(np.stack(moments)[:, None])
        plans[name] = plan
        print(name, plan["arm"], worst, flush=True)
    e = np.column_stack(values)
    moment = np.concatenate(mu, axis=1)
    require(
        e.shape == (1152, len(MODELS))
        and moment.shape == (128, len(MODELS), 3)
        and all(np.isfinite(z).all() for z in (e, moment)),
        "Missing deployment values",
    )
    dest = root / "records/static.npz"
    require(not dest.exists(), "Predictions exist")
    np.savez(dest, energy=e, moment=moment)
    record = dict(
        protocol=selection.SPEC,
        models=MODELS,
        controls=CONTROLS,
        manifest=stamp,
        plans=plans,
        graphs=len(ids),
        pairs=len(rows),
        parity=worst,
        arrays=digest(dest),
        program=digest(Path(__file__)),
        loader=digest(Path(selection.__file__)),
    )
    print(save(dest.with_suffix(".json"), record), flush=True)


def reference(root, manifest, receipt):
    path = root / "records/static.npz"
    d = read(path.with_suffix(".json"), receipt)
    require(
        len(receipt) == 64
        and d["manifest"] == manifest == selection.SIGNED
        and d["program"] == digest(Path(__file__))
        and d["loader"] == digest(Path(selection.__file__))
        and d["protocol"] == selection.SPEC
        and d["graphs"] == 128
        and d["pairs"] == 384
        and d["controls"] == CONTROLS
        and d["parity"] < 1.0e-10
        and tuple(d["models"]) == MODELS
        and set(d["plans"]) == set(BRANCHES)
        and d["arrays"] == digest(path),
        "Offline predictions changed",
    )
    with np.load(path, allow_pickle=False) as src:
        return d, dict(src)


def native(root, manifest, receipt, stamp, base, e):
    path = root / "records/native.npz"
    data = read(path.with_suffix(".json"), stamp)
    require(
        len(stamp) == 64
        and data["manifest"] == manifest
        and data["predictions"] == receipt
        and data["controls"] == CONTROLS
        and tuple(data["models"]) == NATIVE
        and data["cases"] == 384 * len(NATIVE)
        and data["frames"] == 1152 * len(NATIVE)
        and data["keys"] == base["keys"]
        and data["pairs"] == base["pairs"]
        and set(data["maximum"]) == set(LIMITS)
        and all(0 <= data["maximum"][k] <= v for k, v in LIMITS.items())
        and data["arrays"] == digest(path),
        "Missing native control",
    )
    with np.load(path, allow_pickle=False) as z:
        observed = z["energy"]
    gold = e[:, [MODELS.index(k) for k in NATIVE]]
    require(observed.shape == gold.shape and np.isfinite(observed).all(), "Wrong native coverage")
    differences = abs(gold - observed).max(0)
    require(max(differences) < 1.0e-5, "Mismatched static predictions")
    return observed, differences.tolist()


def lock(root, large, contacts, weights, isolated, stamp, receipt, proof):
    doc, rows, ids, base, orig = original(root, large, contacts)
    signed = verified(root, weights, stamp)
    offline, a = reference(root, stamp, receipt)
    np.testing.assert_array_equal(a["energy"][:, :6], orig["energy"])
    np.testing.assert_array_equal(a["moment"][:, :6], orig["moment"])
    values, diff = native(root, stamp, receipt, proof, base, a["energy"])
    require(
        not (isolated / "qm/confirm").exists()
        and digest(isolated / "evidence/spec.md") == ledger.SPEC,
        "Confirmation labels already requested or different protocol",
    )
    out = isolated / "evidence/predictions.npz"
    require(not out.exists() and not out.with_suffix(".json").exists(), "Another lock exists")
    tmp = out.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        energy=a["energy"],
        moment=a["moment"],
        native=values,
        names=np.asarray([[r["left"], r["right"]] for _, r in rows]),
        keys=np.asarray(base["keys"]),
        nearest=np.array([[p["nearest"] for p in r["poses"]] for _, r in rows]),
    )
    os.replace(tmp, out)
    meta = dict(
        protocol=ledger.SPEC,
        plan=ledger.PLAN,
        source=ledger.ISOLATED,
        split="confirm",
        pairs=len(rows),
        rows=len(rows) * 3,
        manifest=stamp,
        arrays=digest(out),
        program=digest(Path(__file__)),
        fit=selection.SPEC,
        controls=CONTROLS,
        native=proof,
        difference=diff,
        offline=receipt,
        history=digest(root / "results/history.json"),
        selection=signed["selection"],
        freeze=signed["freeze"],
        replay=signed["replay"],
        choice=signed["choice"],
        development=signed["origin"]["development"],
        models=MODELS,
        engine=NATIVE,
        graphs=ids,
        orientations=base["orientations"],
        indices=base["indices"],
        records=base["pairs"],
        keys=base["keys"],
        origin=offline["loader"],
        reference=digest(Path(ledger.__file__)),
    )
    print(save(out.with_suffix(".json"), meta), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "large", "contacts", "weights"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    p.add_argument("--seal", nargs=3, metavar=("ISOLATED", "OFFLINE", "NATIVE"))
    opts = vars(p.parse_args())
    seal = opts.pop("seal")
    if seal is None:
        inspect(**opts)
    else:
        lock(**opts, isolated=Path(seal[0]), receipt=seal[1], proof=seal[2])
