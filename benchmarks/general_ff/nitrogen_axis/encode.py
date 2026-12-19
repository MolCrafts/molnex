"""Write exact local coefficients. A static gamma takes the y slot only in a tagged NH2 frame."""

from __future__ import annotations

import molpy as mp
import numpy as np

import axes
from field_response import common as c
from graph_frame import convert
from native_flexible import axes_native
from native_rank import frames
from pyramidal import rigid

KINDS = {axes.NONE, axes.AXIAL, axes.BISECT, axes.ZX}
PROBE = "69f18156fa7cb109e2e80f0ee8d315862b3b5fd8ada74f794a40c863f7842bc3"


def sources(root):
    folder = root / "evidence/probes1"
    meta = c.read(folder / "proof.json", PROBE)
    c.require(meta["module"] == c.digest(rigid.__file__), "Changed geometry")
    return folder, meta, c.read(folder / "record.json", meta["decks"])


def mark(row):
    sites = row.get("sites", [])
    gamma = row.get("gamma", [])
    c.require(
        len(sites) == len(gamma) and len(sites) == len({s[1] for s in sites}),
        "Mismatched NH2 sites",
    )
    marked = {}
    adj = frames.neighbors(row)
    for (_, i, a, j, k), g in zip(sites, gamma, strict=True):
        kind, z, u, v = row["recipe"][i]
        c.require(
            kind == axes.PAIR
            and a == z
            and {u, v} == {j, k}
            and row["z"][i] == 7
            and row["z"][a] > 1
            and row["z"][j] == row["z"][k] == 1
            and adj[i] == {a, j, k}
            and adj[j] == adj[k] == {i}
            and np.isfinite(g)
            and abs(g) <= 0.5,
            "NH2 does not match the exact graph frame",
        )
        marked[i] = g
    return marked


def records(row, x, offset):
    n = len(row["z"])
    t = dict(
        row,
        tinker=list(range(offset, offset + n)),
        coeff=[v + [0.0] * (5 - len(v)) for v in row["coeff"]],
    )
    c.require(
        len(t["recipe"]) == len(t["q"]) == len(t["coeff"]) == len(x) == n, "Missing graph sites"
    )
    marked = mark(row)
    result = []
    for i, recipe in enumerate(t["recipe"]):
        k = recipe[0]
        if k in KINDS:
            (f,) = axes_native.encode(dict(recipe=[recipe], coeff=[t["coeff"][i]]))
            result.append(frames.multipole(i + offset, offset, t["q"][i], f))
        else:
            f = convert.rule(t, i, x)
            if i in marked:
                f["axis"] = "mnx-nh2"
                f["mu"][1] = marked[i]
            result.append(convert.frame_moment(t, i, f))
    return result


def convert_prm(text, sources, xyz):
    doc = mp.io.lammps.TinkerMultipoles.read(mp.io.Text(text))
    c.require(
        doc.type_ids == list(range(1, len(xyz) + 1))
        and all(doc[i].keyword == "multipole" for i in doc.type_ids),
        "Overlapping or missing multipoles",
    )
    start = 0
    for row in sources:
        end = start + len(row["z"])
        for moment in records(row, xyz[start:end], start + 1):
            c.require(doc[moment.type_id].charge == moment.charge, "Changed Tinker charge")
            doc.replace(moment)
        start = end
    c.require(start == len(xyz), "Incomplete local frame coverage")
    raw = bytearray()
    doc.write(raw)
    return raw.decode("utf-8")


def get(folder, book, key):
    path = folder / key
    d = c.read(path / "deck.json", book[key])
    rank = d["settings"]["permanent_rank"]
    c.require(
        rank in (1, 2)
        and not d["production"]
        and d["settings"] == rigid.branch(rank, "gamma" in d["source"][0])
        and set(d["files"]) == {"system.data", "system.prm", "system.key", "system.in"}
        and all(c.digest(path / k) == h for k, h in d["files"].items()),
        "Need a verified nonperiodic static permanent probe",
    )
    old = {k: (path / k).read_text() for k in d["files"]}
    prm = convert_prm(old["system.prm"], d["source"], np.asarray(d["initial"]))
    return d, dict(old, **{"system.prm": prm})
