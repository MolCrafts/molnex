"""Lossless topology tables. Rebuilding a deck needs no weights or model calls."""

from __future__ import annotations

import numpy as np

from field_response.common import digest, require, save
from nitrogen_axis import encode
from permanent_export.topology import Topology, decode, key, load, provenance

# The three archived #122 tables use their original mapped SMILES digests
# as identifiers. Pin the complete files before accepting those identifiers.
# New tables always use the canonical MolPy spelling.
SYNTHETIC_TABLES = frozenset(
    {
        "2b28b5e17747df71faf694fa31930f288f0ae88aef6c10499e5680f20142797d",
        "9f5aa9723a74a3a66470bd0b28c54ed2d48324ecc2221a3a17c35e8b6115a6d9",
        "fae0958bca6e9d677bcab23cedbaff75740c35840792881b12eb57f1abc458ee",
    }
)


def numbers(value, shape):
    array = np.asarray(value)
    require(
        array.shape == shape and array.dtype.kind in "fiu" and np.isfinite(array).all(),
        "Invalid table shape or values",
    )
    return array


def validate(top, d):
    require(
        type(d) is dict
        and set(d)
        == {
            "tables",
            "origin",
            "topology",
            "graph_evaluations",
            "batches",
            "network_calls_per_step",
        }
        and d["origin"] == provenance(top)
        and d["topology"] == top.record()
        and type(d["batches"]) is int
        and 1 <= d["batches"] <= len(top.templates)
        and d["graph_evaluations"] == len(top.templates)
        and d["network_calls_per_step"] == 0
        and set(d["tables"]) == set(top.templates),
        "Table provenance, topology or model mismatch",
    )
    for token, t in top.templates.items():
        row = d["tables"][token]
        flags = {"z", "bonds", "q"}
        if top.rank:
            flags |= {"recipe", "coeff"}
        if t.sites:
            flags |= {"sites", "gamma"}
        require(
            set(row) == flags
            and key(row["z"]) == key(t.graph["z"].tolist())
            and key(row["bonds"]) == key(t.graph["pairs"].tolist()),
            "Changed graph or unwanted branch",
        )
        n = len(row["z"])
        charge = numbers(row["q"], (n,))
        require(abs(charge.sum()) < 1.0e-10, "Changed total charge")
        ties = t.graph["equivalent"].numpy()
        require(
            all(np.ptp(charge[ties == i]) < 1.0e-10 for i in np.unique(ties)),
            "Equivalent atom charges differ",
        )
        if top.rank:
            numbers(row["coeff"], (n, (0, 2, 5)[top.rank]))
            require(key(row["recipe"]) == key(t.recipe), "Changed graph axes")
        if t.sites:
            require(key(row["sites"]) == key([list(s) for s in t.sites]), "Wrong NH2 reference")
            numbers(row["gamma"], (len(t.sites),))
            encode.mark(row)


def write(dest, top, data):
    validate(top, data)
    token = save(dest / "parameters.json", data)
    (dest / "parameters.sha256").write_text(token + "  parameters.json\n")
    return token


def read(folder):
    path = folder / "parameters.json"
    stamp = digest(path)
    require(
        (folder / "parameters.sha256").read_text() == stamp + "  parameters.json\n",
        "Table has changed",
    )
    data = load(path)
    ctx = data["topology"]
    specs = {name: ctx["templates"][k] for name, k in ctx["references"].items()}
    top = decode(dict(ctx["flags"], templates=specs))
    if stamp in SYNTHETIC_TABLES:
        refs = ctx["references"]
        aliases = {old: top.refs[name] for name, old in refs.items()}
        require(
            len(set(aliases.values())) == len(aliases) == len(top.templates)
            and all(aliases[old] == top.refs[name] for name, old in refs.items()),
            "Template graph identities changed",
        )
        top = Topology(top.flags, refs, {old: top.templates[new] for old, new in aliases.items()})
    validate(top, data)
    return top, data, stamp
