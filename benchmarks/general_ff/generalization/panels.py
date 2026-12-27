"""Identity and geometry of the two 27 panels. Only hand out sealed confirmation panels."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from cross_domain.reserve import skeleton_id
from generalization import shef
from generalization.audit import POSES
from generalization.contacts import cartesian
from generalization.geometry import MANIFEST
from generalization.organic import SHEF
from nonbonded.identity import digest, hashtext, native_key, native_pair, pair, read
from nonbonded.sources import inventory

PANEL = "13b8eb160bb0b3d58b1bbb1aa5f087db8f3eaa63eaf0e4bb5e13140abff8a005"
OFFICIAL = "db514ab94b1d7cb513b26caa72dbafb55a090d045312cb71d6546488cd99be95"
SIZES = {"shef": (514, 514), "organic": (512, 1536)}


def locks(name, runs):
    required = ("27A",) if name == "shef" else ("27A", "30A", "31B")
    if name not in SIZES or tuple(runs) != required:
        raise ValueError("Missing preregistered runs")
    stamps = {}
    for task, (folder, key) in runs.items():
        if not isinstance(key, str) or len(key) != 64:
            raise ValueError("Unsigned release")
        data = read(folder / "release/manifest.json", key)
        if (
            data["task"] != task
            or data["schema"] != "molnex.static-readout.v1"
            or data["freeze"] != digest(folder / "evidence/freeze.md")
            or data["protocol"] != digest(folder / "evidence/training.md")
            or data["replay"] != digest(folder / "results/replay.json")
            or not data["tables"]
        ):
            raise ValueError("Changed experiment")
        stamps[task] = key
    return stamps


def coverage(root, des):
    rows, _ = inventory(des)
    prev = read(des / "cache/fitting.json", MANIFEST)
    if [rows["labels"][key] for key in prev["records"]].count("") or len(
        prev["records"]
    ) != 2244:
        raise ValueError("Missing fit monomers")
    # Bytes in the signed fitting cache carry the actual 2,004 fit and 240 dev flags.
    path = des / "cache/fitting.npz"
    if digest(path) != prev["arrays"]:
        raise ValueError("Stale split")
    with np.load(path, allow_pickle=False) as f:
        ids = np.unique(f["pair"][~f["dev"]])
    if len(ids) != 2004:
        raise ValueError("Wrong DES partition")
    prior = {native_pair(rows["labels"][prev["records"][j]]) for j in ids}
    data = read(root / "data/poses.json", POSES)

    def compound(r):
        return pair(*(native_key(data["monomers"][r[k]]["key"]) for k in ("left", "right")))

    new = {compound(r) for r in data["records"] if r["split"] == "fit"}
    if len(new) != 4096 or len(new | prior) != 6100:
        raise ValueError("Mixed domains")
    training = {k for v in (prior | new) for k in v.split("\n")}
    used = {skeleton_id(x) for x in rows["labels"].values()}
    used.update(skeleton_id(compound(r)) for r in data["records"] if r["split"] != "confirm")
    return training, used


def raw(root, name):
    if name == "shef":
        s = read(root / "records/shef.json", SHEF)
        path = root / "records/coords.npy"
        if (
            s["coords"] != digest(path)
            or s["csv"] != shef.LABELS
            or s["zip"] != shef.COORDS
            or s["spec"] != shef.PROTOCOL
            or digest(root / "evidence/acceptance.md") != shef.PROTOCOL
        ):
            raise ValueError("Different data")
        xyz = np.load(path, allow_pickle=False)
        for row in s["records"]:
            if row["role"] == "independent":
                tag = row["label"]
                category = {"P": "pnictogen", "S": "chalcogen"}.get(tag, "halogen")
                yield (
                    dict(row, category=category),
                    xyz[None, row["start"] : row["start"] + row["atoms"]],
                )
    elif name == "organic":
        data = read(root / "data/poses.json", POSES)
        for i, row in enumerate(data["records"]):
            if row["split"] == "confirm":
                yield dict(row, index=i), cartesian(data["orientations"], row)
    else:
        raise ValueError(name)


def groups(root, des, name, stamps):
    if tuple(stamps) != (("27A",) if name == "shef" else ("27A", "30A", "31B")):
        raise ValueError("Missing signed choices")
    catalog = read(root / "records/panel.json", PANEL)
    train, used = coverage(root, des)
    pairs = set()
    count = 0
    for g, x in raw(root, name):
        a, b = [catalog[g[k]] for k in ("left", "right")]
        uid = pair(a["key"], b["key"])
        native = native_pair(uid)
        if (
            g["pair"] != hashtext(uid)
            or native in pairs
            or skeleton_id(uid) in used
            or x.shape != (1 if name == "shef" else 3, len(a["z"]) + len(b["z"]), 3)
            or a["net"]
            or b["net"]
            or not np.isfinite(x).all()
        ):
            raise ValueError(("Overlap, mismatch or nonfinite", g["pair"]))
        pairs.add(native)
        count += len(x)
        if name == "shef" and g["n"] != len(a["z"]):
            raise ValueError("Monomer size mismatch")
        present = sum(native_key(item["key"]) in train for item in (a, b))
        if name == "organic" and g["scope"] == "confirm" and present == 2:
            raise ValueError("Reserved monomer occurred in training")
        yield (
            dict(
                g,
                seen=present,
                elements=sorted(set(a["z"] + b["z"])),
                identity=uid,
                first=a["key"],
                second=b["key"],
            ),
            x,
        )
    if (len(pairs), count) != SIZES[name]:
        raise ValueError("Missing confirmation row")


def sheffield(folder: Path, desc):
    path = folder / "scores.csv"
    if digest(path) != shef.LABELS:
        raise ValueError("Unexpected label file")
    with path.open() as f:
        entries = list(csv.DictReader(f))
    if len(entries) != 1552:
        raise ValueError("Wrong supplement")
    tags = {
        "total": "LCCSD(T*)-F12B_CPIE",
        "m06": "M062X_CPIE",
        "sapt": "SAPT2",
        "coulomb": "Electrostatics",
        "reference_exchange": "Exchange",
        "reference_induction": "Induction",
        "reference_dispersion": "Dispersion",
    }
    vals = []
    for g in desc:
        d = entries[g["index"]]
        if [d[k] for k in ("Fileindex", "Donor", "Acceptor", "Donor_Atom")] != [
            g[k] for k in ("file", "donor", "acceptor", "label")
        ]:
            raise ValueError("Different coordinate pairing")
        vals.append([float(d[v]) for v in tags.values()])
    a = np.asarray(vals)
    if a.shape != (514, len(tags)) or not np.isfinite(a).all():
        raise ValueError("Missing reference")
    return dict(zip(tags, a.T, strict=True))
