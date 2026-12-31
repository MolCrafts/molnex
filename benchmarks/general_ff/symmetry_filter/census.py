"""Compare every weak multipole direction against geometry and equivalent-atom symmetries."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from molecular_anchor import data, evaluate, fit, graph
from symmetry_filter import symmetry as sym

SPEC = "ae6878ab1a84e32295b0e87ffb7960ab4e6cec56d5595255075a73ba54caa6a9"
PRIOR = "6848e114f8736d26520aa6069743cb5432dd769a81406a504d9e80dcf24ac35c"


def load(root, parent, contacts, prior):
    require(
        c.digest(root / "evidence/spec.md") == SPEC
        and c.digest(parent / "records/evaluation.json") == PRIOR,
        "Wrong study",
    )
    pred, w, stats = fit.lock(parent, evaluate.PIN)
    sources, _, _ = data.load(parent, contacts, prior)
    keys = c.read(parent / "records/graphs.json", data.GRAPHS)["index"]
    labels = {}
    for phase in graph.COUNT:
        ix = [k for k, item in keys.items() if item["phase"] == phase]
        d = evaluate.label(parent, phase, ix)
        for k, r in d["targets"].items():
            labels[k] = (phase, r)
    return sources, w, stats, pred["tables"], labels


def deltas(record, sm):
    primary = data.target(record)
    differences = [data.target(o) - primary for o in record["orientations"].values()]
    return np.vstack([primary - sm.origin, *differences])


def summary(items):
    weak = [r for r in items if r["weak"]]
    stable = [r for r in items if not r["weak"]]

    def stats(t):
        seen = [r[t] for r in weak]
        return dict(
            match=sum(r["coverage"] > 0.99 for r in seen),
            any_symmetry=sum(r["operations"] > 1 for r in seen),
            others=sum(r[t]["operations"] > 1 for r in stable),
            improper=sum(r["improper"] > 0 for r in seen),
            exchange=sum(r["exchanges"] > 0 for r in seen),
            coverage=evaluate.dist([r["coverage"] for r in seen]),
            worst_leak=max(r["leakage"] for r in seen),
        )

    return dict(
        n=len(items),
        ill=len(weak),
        directions=sum(r["weak"] for r in weak),
        planar=sum(r["thickness"] < 1e-4 for r in weak),
        strict=stats("strict"),
        loose=stats("loose"),
        weak_target=evaluate.dist([r["weak_target"] for r in weak]),
        weak_spread=evaluate.dist([r["weak_spread"] for r in weak if r["weak_spread"] is not None]),
    )


def signature():
    return dict(
        spec=SPEC,
        study=PRIOR,
        predictions=evaluate.PIN,
        graph=data.GRAPHS,
        census=c.digest(__file__),
        operator=c.digest(sym.__file__),
    )


def run(root, parent, contacts, prior):
    sources, _, stats, models, labels = load(root, parent, contacts, prior)
    out = {}
    for tag, item in sources.items():
        sm = data.build(item, stats)
        phase, r = labels[tag]
        record = sym.diagnose(item, sm, deltas(r, sm))
        require(
            abs(record["condition"] / models[tag]["audit"]["condition"] - 1) < 1e-6,
            "Geometry replay",
        )
        out[tag] = dict(phase=phase, **record)
        if len(out) % 64 == 0:
            print(len(out), flush=True)
    totals = {k: summary([d for d in out.values() if d["phase"] == k]) for k in graph.COUNT}
    for key, counts in totals.items():
        print(key, counts["ill"], counts["strict"]["match"], counts["loose"]["match"])
    print(
        c.save(
            root / "records/symmetry.json",
            dict(signature=signature(), summary=totals, diagnostics=out),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "contacts", "prior"):
        parser.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
