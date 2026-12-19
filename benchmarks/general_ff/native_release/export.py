"""Select one release, specialize by chemistry or write a standalone native input."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from native_release import finite, weights
from native_tables import inference, schema
from native_tables.export import request
from nonbonded.identity import digest, parse, save


def decode(req):
    if not isinstance(req, dict):
        raise ValueError("A system request is required")
    if "molecules" in req:
        items = finite.decode(req)
        domain = sorted({z for s, _ in items.values() for z in parse(s)["z"]})
    else:
        if req.get("method") != "molecular":
            raise ValueError("Use an explicit molecular solver for a periodic box")
        domain, items = schema.decode(req)
    return domain, items


def specialize(items, states, mode, w, proj, periodic, *, dinitrogen=False):
    # A periodic template can interact with images of itself. For a finite
    # cluster only the other molecules can supply an external contact.
    cats = {s: weights.classify(a, len(w)) for s, a in states.items()}
    rows = {}
    tables = {}
    for name, (s, _) in items.items():
        if s not in rows:
            active = np.unique(
                np.concatenate([cats[t] for k, (t, _) in items.items() if periodic or k != name])
            )
            rows[s] = weights.materialize(
                states[s], active, mode, w, proj, dinitrogen=dinitrogen and not periodic
            )
        tables[name] = dict(rows[s])
    return tables


def render(dst, req, items, loaded, meta):
    mode = req["mode"]
    model, w, proj = loaded
    if mode != meta["mode"]:
        raise ValueError("Wrong physical mode")
    distinct = dict.fromkeys(s for s, _ in items.values())
    states = {s: inference.observe(s, model) for s in distinct}
    periodic = "templates" in req
    tables = specialize(items, states, mode, w, proj, periodic)
    if periodic:
        from native_tables.periodic import export

        export(
            dst,
            req,
            items,
            tables,
            {s: v[3] for s, v in states.items()},
            lock=meta["freeze"],
            frozen=meta["signed"],
        )
    else:
        finite.export(dst, req, items, tables, meta)
    rec = save(dst / "request.json", req)
    info = dict(
        meta,
        graphs=len(states),
        copies=sum(len(x) for _, x in items.values()),
        deck=digest(dst / "deck.json"),
        request=rec,
        graph_calls_per_step=0,
        active_categories=sorted({i for t in tables.values() for i in t["category"]}),
    )
    save(dst / "inference.json", info)
    return info


def execute(root, req, version, destination=None, *, slice_only=False):
    elements, items = decode(req)
    meta = weights.plan(root, version, req["mode"], elements)
    if destination is None:
        return meta
    dest = Path(destination)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        work = Path(temp) / "selected"
        if slice_only:
            inference.copy_selection(root, work, meta)
        else:
            meta = render(work, req, items, weights.load(root, meta), meta)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        work.rename(dest)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("--version", choices=sorted(weights.SEALED), required=True)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--plan", action="store_true")
    out.add_argument("--slice", type=Path)
    out.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    info = execute(
        args.weights,
        request(args.request),
        args.version,
        args.out or args.slice,
        slice_only=args.slice is not None,
    )
    print(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
