"""Generate the frozen graph and coordinate parameter tables before reading QM files."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from conditioned.assignment import BANDS
from conditioned.conformers import coordinate_views
from conditioned.table import ADAPTER, infer, load_model
from conditioned.train_adapter import PANEL, SELECTION
from conditioned.validate import dense
from export_system import B8M
from medium.shards import names
from medium.static_tables import charge_checks
from medium.validate_reference import checked, digest, panels, read
from predict import graph
from reference import ELEMENTS
from routed.review_routes import frozen
from train import atomic_save, load_weights, save_json

ALTERNATIVES = "c7acb5c5ee7623bb94bf98d85ad3c9680e567c92c1ef70567efdaed419b1add0"
OLD_CONTROLS = "3e6f12e7004fd4a457a668b3d381fce86f307e2f5669aa0b968ba835eb90bf67"
OLD_GRAPH = "3b86e11f453f87d2a3f7548bb1057d2fa5b033bb9c55f2369267c5326ff31fef"


def inputs(root, route, challenge):
    books = panels(root / "prior", route, challenge)
    directory = root / "probes"
    panel = read(checked(directory / "panel.json", PANEL))
    checked(directory / "points.npz", panel["points_sha256"])
    picked = read(checked(directory / "selection.json", SELECTION))
    rows = panel["records"]
    if (
        panel["selection"] != SELECTION
        or len(rows) != 528
        or Counter(r["band"] for r in rows) != BANDS
        or picked["overlap"]
        or any({k: r[k] for k in v} != v for r, v in zip(rows, picked["records"], strict=True))
    ):
        raise ValueError("Selection changed")
    books["fresh"] = (directory, rows)
    for tag in ("uid", "group"):
        if len({r[tag] for _, seq in books.values() for r in seq}) != 1712:
            raise ValueError("Panel overlap")
    return books


def alternatives(root):
    d = read(checked(root / "analysis/conformers.json", ALTERNATIVES))
    if d["selection"] != SELECTION or d["code"] != digest(
        Path(__file__).with_name("conformers.py")
    ):
        raise ValueError("Generated coordinate implementation changed")
    return d["records"]


@torch.inference_mode()
def controls(root, books, route):
    folder = root / "analysis"
    prior = root / "prior/analysis"
    previous = load_weights(checked(prior / "baselines.pt", OLD_CONTROLS), "cpu")
    graph_only = load_weights(checked(prior / "selected.pt", OLD_GRAPH), "cpu")
    models, hashes = frozen(route)
    data = {}
    drift = 0.0
    for tag, (_, rows) in books.items():
        for r in rows:
            uid = r["uid"]
            g = graph(r["z"], r["graph"])
            item = {}
            for name in ("b7s", "b7e"):
                value = previous[uid][name] if tag != "fresh" else models[name](g)
                drift = max(drift, charge_checks(value, r, g))
                item[name] = value
            if tag != "fresh":
                item["b8m"] = graph_only[uid]["effective"]
            data[uid] = item
    path = folder / "controls.pt"
    atomic_save(data, path)
    save_json(
        dict(
            source=hashes,
            prior=OLD_CONTROLS,
            panel=PANEL,
            count=len(data),
            sha256=digest(path),
            drift=drift,
        ),
        path.with_suffix(".json"),
    )
    print(len(data), drift, digest(path))


def difference(one, other):
    torch.testing.assert_close(one, other, atol=1e-10, rtol=0)
    return float((one - other).abs().max())


def only(folder, els, info):
    # This temporary directory contains no unused weights and has no path to a fallback.
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        p = Path(tmp)
        (p / "b8m").mkdir()
        for name in ("manifest.json", "manifest.sha256", *names(els, "effective")):
            (p / "b8m" / name).hardlink_to(folder / "b8m" / name)
        shutil.copyfile(folder / ADAPTER, p / ADAPTER)
        net, header = load_model(p, els, B8M, info["source"], info["key"], info["step"])
    if set(header["used"]) != set(names(els, "effective")):
        raise ValueError("Unexpected component")
    return net


@torch.inference_mode()
def produce(root, books, weights):
    start = time.monotonic()
    out = root / "analysis"
    info = read(out / "frozen.json")
    model, _ = load_model(weights, ELEMENTS, B8M, info["source"], info["key"], info["step"])
    alternate = alternatives(root)
    baseline = read(out / "controls.json")
    data = load_weights(checked(out / "controls.pt", baseline["sha256"]), "cpu")
    groups = defaultdict(list)
    for name, (_, rows) in books.items():
        for r in rows:
            groups[tuple(sorted(set(r["z"])))].append((name, r))
    errors = dict(dense=0.0, slice=0.0, charge=0.0, parent=0.0)
    checks = 0
    for i, (els, entries) in enumerate(sorted(groups.items())):
        part = only(weights, els, info)
        views = []
        order = []
        for name, r in entries:
            uid = r["uid"]
            g = graph(r["z"], r["graph"])
            choices = (
                coordinate_views(r, alternate[uid])
                if name == "fresh"
                else [("matched", np.asarray(r["x"]))]
            )
            for tag, x in choices:
                views.append(dict(g, x=torch.tensor(x, dtype=torch.double)))
                order.append((r, tag))
        control, _ = infer(model, views)
        selected, _ = infer(part, views)
        for (r, tag), g, (q, base), (p, p0) in zip(order, views, control, selected, strict=True):
            uid = r["uid"]
            errors["slice"] = max(errors["slice"], difference(q, p), difference(base, p0))
            errors["charge"] = max(
                errors["charge"], charge_checks(p, r, g), charge_checks(p0, r, g)
            )
            item = data[uid]
            if tag == "matched":
                ordinary = part.parent(g, reference=True)["effective"]
                explicit, _ = dense(part, g)
                errors["dense"] = max(errors["dense"], difference(explicit, p))
                errors["parent"] = max(errors["parent"], difference(ordinary, p0))
            if "b8m" in item:
                errors["parent"] = max(errors["parent"], difference(item["b8m"], p0))
            else:
                item["b8m"] = p0.clone()
            if tag in item:
                raise ValueError("Duplicate prediction")
            item[tag] = p.clone()
            checks += 1
        if i % 15 == 0:
            print(i, len(groups), checks, round(time.monotonic() - start, 1), flush=True)
    total = 1712 + 2 * 528 + sum(v["x"] is not None for v in alternate.values())
    if (
        checks != total
        or len(data) != 1712
        or any(not {"b7s", "b7e", "b8m", "matched"} <= set(v) for v in data.values())
    ):
        raise ValueError("Inconsistent condition counts")
    path = out / "tables.pt"
    atomic_save(data, path)
    proof = dict(
        parent=B8M,
        model=info["source"],
        panel=PANEL,
        conditions=checks,
        controls=baseline["sha256"],
        alternative=ALTERNATIVES,
        tables=digest(path),
        errors=errors,
        groups=len(groups),
        records=len(data),
        seconds=time.monotonic() - start,
    )
    save_json(proof, out / "tables.json")
    print(proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "route", "challenge"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--weights", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    books = inputs(a.root, a.route, a.challenge)
    if a.weights is None:
        controls(a.root, books, a.route)
    else:
        produce(a.root, books, a.weights)
