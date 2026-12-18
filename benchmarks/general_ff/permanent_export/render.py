"""Render validated tables and coordinates into native LAMMPS single-point input."""

from __future__ import annotations

import numpy as np

from field_response.common import digest, require, save
from native_rank import export
from nitrogen_axis import encode
from permanent_export import coordinates, tables
from pyramidal import atoms, rigid


def program(top):
    # v3 provides the same script for finite clusters, with the earlier gas16
    # outer radius. Adapt only the Coulomb cutoff or the AMOEBA exclusion.
    settings = dict(top.flags, steps=0, profile="gas16")
    text = export.program(settings, [])
    a = "neigh_modify every 1 delay 0 check yes"
    if top.rank:
        require(text.count(a + "\n") == 1 and "mpole/rspace" in text, "Different AMOEBA script")
        text = text.replace(a + "\n", a + " exclude molecule/intra all\n")
    else:
        require(text.count("coul/cut 19.0\n") == 1, "Different point script")
        text = text.replace("coul/cut 19.0\n", "coul/cut 24.0\n")
    require(
        text.count("exclude molecule/intra all") == 1
        and text.count("run 0\n") == 1
        and "polar/rspace" not in text
        and "boundary f f f" in text,
        "Unexpected active forces",
    )
    return text


def raw(row):
    # The graph writer replaces every multipole record. Construct just the type
    # and connectivity sections. No rigid projection or geometry fit is needed.
    site = dict(atoms=[], mu=[0.0, 0.0, 0.0], theta=np.zeros((3, 3)).tolist())
    return {**{k: row[k] for k in ("z", "bonds", "q")}, "frames": [site] * len(row["z"])}


def native(top, rows, positions, engine):
    """Assemble the primitive interaction records in instance order."""
    require(engine in ("stock", "graph"), "Choose stock or graph")
    xyz = np.concatenate(positions)
    local = {
        str(i): raw(t) if engine == "graph" else rigid.place(t, x)
        for i, (t, x) in enumerate(zip(rows, positions, strict=True), 1)
    }
    files = {"system.in": program(top), "system.data": atoms.data(local, xyz, bool(top.rank))}
    if top.rank:
        text = atoms.permanent(local)
        if engine == "graph":
            text = encode.convert_prm(text, rows, xyz)
            require(
                text.count("multipole-mnx-nh2 ") == sum(len(t.get("sites", [])) for t in rows),
                "Lost NH2 amplitude",
            )
        files["system.prm"] = text
        files["system.key"] = "cutoff 24\ntaper 22\n"
    return files


def render(dest, top, data, structure, engine, token):
    tables.validate(top, data)
    index, positions = coordinates.bind(top, structure)
    rows = [data["tables"][m["graph"]] for m in index]
    files = native(top, rows, positions, engine)
    hashes = {}
    for name, text in files.items():
        with (dest / name).open("x") as f:
            f.write(text)
        hashes[name] = digest(dest / name)
    graph = engine == "graph" or top.rank == 0
    report = dict(
        parameters=token,
        files=hashes,
        instances=index,
        settings=top.flags,
        engine=engine,
        requires_extension="multipole-mnx-" in files.get("system.prm", ""),
        native_scope="nonperiodic intermolecular permanent electrostatics only",
        forces="internal graph derivatives" if graph else "rigid force and torque only",
        steps=0,
        network_calls_per_step=0,
        production=False,
    )
    save(dest / "deck.json", report)
    return report
