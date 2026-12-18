"""Check inputs and separate the label-free roster from the fitting subset."""

from __future__ import annotations

import numpy as np

from field_response import common as c
from field_response.common import require
from molecular_anchor import graph
from molecular_anchor import operator as op
from recorded_sources import sources_for

GRAPHS = "a43199039334d807b6e0b11f97e834403d96e9492dbfbc3c0a35fa52605415ea"


def load(root, contacts, prior):
    doc, tables = graph.frozen(contacts, prior)
    record = c.read(root / "records/graphs.json", GRAPHS)
    arrays = root / "records/graphs.npz"
    require(
        c.digest(root / "evidence/spec.md") == graph.SPEC
        and record["signature"] == graph.signature(sources_for(root / "records/graphs.json"))
        and c.digest(arrays) == record["arrays"]
        and set(record["index"]) == set(tables),
        "Changed graph program or arrays",
    )
    with np.load(arrays, allow_pickle=False) as z:
        hidden = z["hidden"]
        eq = z["groups"]
    sources = {}
    for tag, r in record["index"].items():
        sl = slice(r["start"], r["start"] + r["n"])
        mol = doc["monomers"][tag]
        require(r["phase"] == mol["split"] and r["n"] == len(mol["x"]), "Graph split or length")
        sources[tag] = (tables[tag]["parent"], np.asarray(mol["x"]), hidden[sl], eq[sl])
    fitted = c.read(root / "records/fit-moments.json", graph.TRAIN)
    require(
        fitted["split"] == "fit"
        and fitted["pilot"] == graph.PROBE
        and set(fitted["targets"])
        == {k for k, r in record["index"].items() if r["phase"] == "fit"},
        "Train-only labels required",
    )
    train = fitted["targets"]
    h = np.vstack([sources[k][2] for k in train])
    z = np.concatenate([sources[k][0]["z"] for k in train])
    return sources, op.prepare(h, z), train


def target(entry):
    b = np.r_[entry["dipole"], np.asarray(entry["quadrupole"]).ravel()]
    t = b[3:].reshape(3, 3)
    require(
        np.isfinite(b).all() and abs(np.trace(t)) < 1.0e-8 and abs(t - t.T).max() < 1.0e-9,
        "Invalid moment tensor",
    )
    return b


def build(item, stats):
    parent, x, hidden, groups = item
    return op.system(graph.admissible(parent), x, hidden, groups, stats)


def rows(design, delta, scale):
    require(
        design.ndim == 3
        and design.shape[:2] == delta.shape
        and delta.shape[1] == 12
        and min(scale) > 0,
        "Invalid fit design",
    )
    weight = 1 / (np.repeat(scale, [3, 9]) * np.sqrt(2 * len(design)))
    return (design * weight[None, :, None]).reshape(-1, design.shape[-1]), (
        delta * weight[None, :]
    ).ravel()


def training(sources, stats, train):
    design = []
    delta = []
    for tag, rec in train.items():
        sm = build(sources[tag], stats)
        design.append(sm.design())
        delta.append(target(rec) - sm.origin)
    delta = np.stack(delta)
    scale = np.array(
        [np.sqrt(np.mean(np.sum(u**2, axis=1))) for u in (delta[:, :3], delta[:, 3:])]
    )
    return *rows(np.stack(design), delta, scale), scale
