"""Protocol 46 fixed geometry and the complete switch table for native validation."""

from __future__ import annotations

import numpy as np

from native_rank import contact, fixtures
from nonbonded.identity import digest, read

PILOT = {0, 11, 3, 8, 6, 125, 158, 298, 1325}


def load(rank, contacts):
    manifest = read(rank / "evidence/shef.json", contact.STUDY)
    entries = read(contacts / "records/full.json", manifest["source"])["records"]
    path = rank / "records/shef.npz"
    if digest(path) != manifest["arrays"]:
        raise ValueError("Different rank diagnostics")
    with np.load(path, allow_pickle=False) as data:
        values = {k: data[k] for k in data.files}
    first = set(values["number"][np.unique(values["diameter"], return_index=True)[1]].tolist())
    if first | {125, 158, 298, 1325} != PILOT:
        raise ValueError("Changed pilot")
    rows = {}
    for i, case in enumerate(entries):
        num = case["number"]
        val = {k: v[i].item() for k, v in values.items()}
        if (
            any(case[k] != val[k] for k in ("number", "label", "seen", "total", "s27"))
            or num in rows
        ):
            raise ValueError("Unaligned case")
        rows[num] = (case, val)
    if len(rows) != 514 or sum(v["representable"] for _, v in rows.values()) != 68:
        raise ValueError("Panel changed")
    return rows


def sample():
    # Explicit-H butane from RDKit EmbedMolecule, seed 137, MMFF optimization.
    # Frozen Cartesian input so deployment does not need a geometry generator.
    return [
        dict(
            smiles="[C:1]([C:2]([C:3]([C:4]([H:12])([H:13])[H:14])([H:10])[H:11])([H:8])[H:9])([H:5])([H:6])[H:7]",
            xyz=[
                [1.523963, 0.504221, -0.354595],
                [0.676495, -0.74099, -0.143804],
                [-0.595768, -0.481794, 0.663571],
                [-1.585728, 0.431336, -0.043081],
                [2.459696, 0.240714, -0.858085],
                [1.007918, 1.239595, -0.978763],
                [1.774734, 0.975384, 0.601013],
                [1.279397, -1.4874, 0.38702],
                [0.419042, -1.1754, -1.116806],
                [-0.33789, -0.053833, 1.639315],
                [-1.085928, -1.443089, 0.858638],
                [-1.184977, 1.442326, -0.161236],
                [-2.509065, 0.507059, 0.540229],
                [-1.841891, 0.041872, -1.033417],
            ],
        ),
        fixtures.molecule(
            "[O:1]([H:2])[H:3]",
            [[0, 0, 0], [0.9572, 0, 0], [-0.239987, 0.927297, 0]],
            [0.25, 4.65, 0.5],
        ),
    ]


def requests(records, phase):
    if phase in {"pilot", "example"}:
        for cfg in fixtures.switches():
            mode = fixtures.name(cfg)
            yield (
                "butane-" + mode,
                None,
                mode,
                dict(cfg, molecules=sample(), steps=128 if cfg["short_range"] == "27A" else 0),
                None,
            )
    if phase == "example":
        return
    if phase not in {"pilot", "all"}:
        raise ValueError("Unsupported phase")
    if phase == "pilot":
        records = {k: r for k, r in records.items() if k in PILOT}
    yield from contact.requests(records)
