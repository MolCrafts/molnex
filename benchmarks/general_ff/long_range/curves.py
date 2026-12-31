"""Reopen the 29 roster and coordinates and separate the two stages of confirmation."""

from __future__ import annotations

import numpy as np

from generalization.panels import locks
from long_range.graphs import QUALITY
from long_range.quality import DATA, inventory, portions
from nonbonded.identity import hashtext, pair, read

RESERVE = "a0827eecbbf3563d9428ea90552bd0b5228aed07d8b14c6d60aafac96c269245"
EXTERNAL = "b1ed97a619b3c825059f304ea64d55ecb563f642b84fc619238dd82312facb41"
PARTITIONS = ("A", "B", "X")
MAIN = {"A": 666, "B": 561, "X": 1188}


def required(section, runs):
    if section not in PARTITIONS:
        raise ValueError("Unknown partition")
    return locks("shef" if section == "A" else "organic", runs)


def inputs(root, section, stamps):
    expected = ("27A",) if section == "A" else ("27A", "30A", "31B")
    if tuple(stamps) != expected or section not in PARTITIONS:
        raise ValueError("Missing frozen candidate")
    src = root / "records"
    meta = read(src / "reserve.json", RESERVE)
    raw = read(src / "quality.json", QUALITY)
    if meta["geometry"] != DATA or raw["data"] != DATA or raw["force_qualified"]:
        raise ValueError("Changed energy or reference quality")
    chosen = [r for r in meta["records"] if not r["reason"] and r["partition"] == section]
    if (
        sum(g["label"] == "main" for g in chosen) != MAIN[section]
        or len({g["pair"] for g in chosen}) != len(chosen)
        or sum(g["polar_elements"] for g in chosen) != 1
    ):
        raise ValueError("Missing curve")
    r1 = read(src / "r1.json", meta["r1"])["tables"]
    cat = read(src / "catalog.json", meta["catalog"])
    external = read(src / "catalog-official.meta.json", EXTERNAL)
    tables = read(src / "catalog-official.json", external["records"])
    if set(cat) != set(tables) or set(cat) != set(r1) or external["catalog"] != meta["catalog"]:
        raise ValueError("Missing table")
    records, fields = inventory(root)
    desc = []
    for g in chosen:
        i = g["index"]
        raw = records[i]
        a, b = g["left"], g["right"]
        if (raw["a"], raw["b"], raw["frames"], raw["index"]) != (a, b, g["frames"], i):
            raise ValueError("Curve alias")
        label = pair(cat[a]["key"], cat[b]["key"])
        z, x, s = portions(raw, fields)
        if (
            z.tolist() != cat[a]["z"] + cat[b]["z"]
            or raw["n"] != len(cat[a]["z"])
            or not np.isfinite(x).all()
            or hashtext(label) != g["pair"]
            or not np.all(np.diff(fields["gap"][s]) > 0)
        ):
            raise ValueError("Changed atom order or coordinates")
        for k in (a, b):
            if not ("params" in tables[k]["ff"] and r1[k]["smiles"] == cat[k]["smiles"]):
                raise ValueError("Missing FF-26 or R1")
        if all("params" in tables[k]["pol"] for k in (a, b)) != g["polar_elements"]:
            raise ValueError("Unexpected Pol support")
        desc.append(dict(g, first=cat[a]["key"], second=cat[b]["key"]))
    return desc, records, fields, r1, tables
