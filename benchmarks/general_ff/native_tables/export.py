"""Plan, specialize or export a frozen B8-M table. Output paths must be new."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from cross_domain.freeze import LOCK, OUT
from native_tables.inference import copy_selection, inspect, load, materialize, observe
from native_tables.schema import decode
from nonbonded.identity import digest, save
from nonbonded.pair_export import NAMES, emit_deck


def render(dest, req, items, loaded):
    model, w, proj, meta = loaded
    mode = req["mode"]
    if mode != meta["mode"]:
        raise ValueError("Readout mismatch")
    states = {s: observe(s, model) for s in dict.fromkeys(s for s, _ in items.values())}
    tables = {}
    if "molecules" in req:
        for name, other in zip(NAMES, reversed(NAMES), strict=True):
            s = items[name][0]
            partner = states[items[other][0]][1]
            tables[name] = materialize(states[s], partner, mode, w, proj)
        xyz = np.concatenate([x[0] for s, x in items.values()])
        emit_deck(dest, tables, xyz, req["steps"], LOCK, OUT)
    else:
        from native_tables.periodic import export

        use = np.unique(np.concatenate([v[1] for v in states.values()]))
        by_graph = {s: materialize(v, use, mode, w, proj) for s, v in states.items()}
        for name, (s, _) in items.items():
            tables[name] = dict(by_graph[s])
        export(dest, req, items, tables, {s: v[3] for s, v in states.items()})
    save(dest / "request.json", req)
    meta = dict(
        meta,
        graphs=len(states),
        copies=sum(len(x) for s, x in items.values()),
        deck=digest(dest / "deck.json"),
        request=digest(dest / "request.json"),
    )
    save(dest / "inference.json", meta)
    return meta


def execute(root, req, destination=None, *, specialize=False):
    elements, items = decode(req)
    mode = req["mode"]
    if destination is None:
        return inspect(root, elements, mode)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "new"
        if specialize:
            meta = inspect(root, elements, mode)
            copy_selection(root, stage, meta)
        else:
            meta = render(stage, req, items, load(root, elements, mode))
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        stage.rename(destination)
    return meta


def request(path):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("Repeated request field " + key)
            obj[key] = value
        return obj

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    output = p.add_mutually_exclusive_group(required=True)
    output.add_argument("--plan", action="store_true", help="Read manifests only")
    output.add_argument("--slice", type=Path, help="Copy just the selected weights")
    output.add_argument("--out", type=Path, help="Generate native tables and a rigid NVE input")
    a = p.parse_args()
    torch.set_num_threads(1)
    report = execute(
        a.weights, request(a.request), a.slice or a.out, specialize=a.slice is not None
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
