"""One CPU graph inference per unique template. No coordinates enter a network."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import torch

from conditioned.molecular_tables import OLD_CONTROLS, OLD_GRAPH, PANEL, inputs
from medium.batch import infer
from medium.fit import FROZEN
from medium.shards import OPTIONS, load
from medium.static_tables import compare, inspect, subset_only
from medium.validate_reference import PANELS as HISTORICAL
from medium.validate_reference import checked, digest, read
from predict import graph
from production.freeze import ORIGINAL, TRIAL
from production.quantum import PANELS, panels
from reference import ELEMENTS
from routed.review_routes import frozen
from train import atomic_save, load_weights, save_json

PILOT = "f66d19545377b842c7613506c39c506950915bcabb87c4c3d4615696128f3298"
SOURCES = {**HISTORICAL, "fresh": PANEL, **PANELS}
TOTAL = 2864


def inventory(root, conditioned, route, challenge):
    old = inputs(conditioned, route, challenge)
    linked = panels(root)
    books = {**old, **{k: (root / k, list(d.values())) for k, d in linked.items()}}
    if set(books) != set(SOURCES):
        raise ValueError("Missing input panel")
    rows = [r for name, (_, data) in books.items() if name != "alternate" for r in data]
    if len(rows) != TOTAL or any(len({r[k] for r in rows}) != TOTAL for k in ("uid", "group")):
        raise ValueError("The graph inventory is not disjoint")
    # Exclude all coordinates, surface grids and electronic properties here.
    graphs = {r["uid"]: {k: r[k] for k in ("uid", "net", "z", "graph")} for r in rows}
    return books, graphs


def save(root, name, data, header):
    folder = root / "analysis"
    folder.mkdir(exist_ok=True)
    file = folder / (name + ".pt")
    if file.exists() or file.with_suffix(".json").exists():
        raise FileExistsError(file)
    atomic_save(data, file)
    record = dict(panels=SOURCES, tables=digest(file), count=len(data), **header)
    save_json(record, file.with_suffix(".json"))
    return record


def pilot_folder(conditioned):
    folder = conditioned / "prior/shards/b8m"
    manifest = read(checked(folder / "manifest.json", PILOT))
    if manifest["source"] != ORIGINAL or manifest["parents"] != FROZEN or manifest["step"] != 36920:
        raise ValueError("Unrecognized pilot model")
    return folder


@torch.inference_mode()
def controls(root, conditioned, route, records):
    start = time.monotonic()
    models, hashes = frozen(route)
    if any(hashes[k] != h for k, h in FROZEN.items()):
        raise ValueError("Control is not the frozen ancestor")
    pilot, _ = load(pilot_folder(conditioned), ELEMENTS, "joint", expected_hash=PILOT)
    prior = conditioned / "prior/analysis"
    base = load_weights(checked(prior / "baselines.pt", OLD_CONTROLS), "cpu")
    previous = load_weights(checked(prior / "selected.pt", OLD_GRAPH), "cpu")
    if set(base) != set(previous) or len(base) != 1184 or not base.keys() <= records.keys():
        raise ValueError("Historical inventory mismatch")
    tables = {}
    drift = 0.0
    history = 0.0
    for i, (uid, row) in enumerate(records.items(), 1):
        g = graph(row["z"], row["graph"])
        parent = dict(b7s=models["b7s"](g), physical=models["b5all"](g))
        ref = pilot(g, reference=True)
        drift = max(drift, inspect(parent, row, g), inspect(ref, row, g))
        if uid in base:
            history = max(
                history,
                compare(previous[uid], ref, "joint"),
                compare(base[uid], dict(physical=parent["physical"]), "physical"),
                float((base[uid]["b7s"] - parent["b7s"]).abs().max()),
            )
        tables[uid] = dict(parent=parent, pilot=ref)
        if i % 256 == 0:
            print("controls", i, round(time.monotonic() - start, 2), history, flush=True)
    if not 0 <= history <= 1e-10 or not 0 <= drift <= 1e-10:
        raise ValueError("Legacy predictions changed")
    return save(
        root,
        "controls",
        tables,
        dict(
            seconds=time.monotonic() - start,
            charge_error=drift,
            history_error=history,
            parents=FROZEN,
            source=ORIGINAL,
            manifest=PILOT,
        ),
    )


@torch.inference_mode()
def sliced(records, source, stamp, local):
    """Exercise each task with all files outside its exact read set absent."""
    since = time.monotonic()
    groups = defaultdict(list)
    for r in records.values():
        groups[tuple(sorted(set(r["z"])))].append(r)
    tables = {}
    summary = dict(
        combinations=len(groups),
        by_set={},
        charge_error=0.0,
        max_error=0.0,
        checks=0,
        manifest=stamp,
    )
    with tempfile.TemporaryDirectory(dir=local) as scratch:
        tmp = Path(scratch)
        weights = tmp / "weights"
        shutil.copytree(source, weights)
        full, header = load(weights, ELEMENTS, "joint", expected_hash=stamp)
        summary["source"] = header["source"]
        for i, (elements, rows) in enumerate(sorted(groups.items()), 1):
            gs = [graph(r["z"], r["graph"]) for r in rows]
            refs = [full(g, reference=True) for g in gs]
            for ref, g, r in zip(refs, gs, rows, strict=True):
                summary["charge_error"] = max(summary["charge_error"], inspect(ref, r, g))
            profiles = {}
            for profile in OPTIONS:
                part, meta = subset_only(weights, elements, profile, stamp, tmp)
                output = [tab for _, batch in infer(part, gs) for tab in batch]
                errors = []
                for g, r, ref, tab in zip(gs, rows, refs, output, strict=True):
                    h = full.core.encoder(g) if profile == "response" else None
                    errors.append(compare(ref, tab, profile, h))
                    if profile == "joint":
                        summary["charge_error"] = max(summary["charge_error"], inspect(tab, r, g))
                        tables[r["uid"]] = tab
                summary["max_error"] = max(summary["max_error"], max(errors))
                summary["checks"] += len(errors)
                profiles[profile] = dict(
                    retained=meta["retained"],
                    bytes=meta["bytes"],
                    loaded=sorted(meta["used"]),
                    maximum=max(errors),
                )
                del part
            summary["by_set"][",".join(map(str, elements))] = dict(
                examples=len(rows), profiles=profiles
            )
            if i % 10 == 0 or i == len(groups):
                print(
                    i,
                    len(tables),
                    round(time.monotonic() - since, 2),
                    summary["max_error"],
                    flush=True,
                )
    if set(tables) != set(records) or summary["checks"] != len(records) * len(OPTIONS):
        raise ValueError("Missing slicing checks")
    return tables, dict(summary, seconds=time.monotonic() - since)


def load_tables(root, records, *, test=False):
    outputs = {}
    ids = {}
    for name in ("controls", "pilot-test" if test else "selected"):
        file = root / "analysis" / (name + ".json")
        h = read(file)
        if h["panels"] != SOURCES or h["count"] != TOTAL or not 0 <= h["charge_error"] <= 1e-10:
            raise ValueError("Table header changed")
        if name == "controls":
            if (
                h["parents"] != FROZEN
                or h["source"] != ORIGINAL
                or h["manifest"] != PILOT
                or not 0 <= h["history_error"] <= 1e-10
            ):
                raise ValueError("Wrong controls")
        else:
            frozen = (
                read(root / "analysis/frozen.json")
                if not test
                else dict(source=ORIGINAL, manifest=PILOT)
            )
            if (
                h["source"] != frozen["source"]
                or h["manifest"] != frozen["manifest"]
                or h["checks"] != TOTAL * len(OPTIONS)
                or not 0 <= h["max_error"] <= 1e-10
            ):
                raise ValueError("Wrong release")
        outputs[name] = load_weights(checked(file.with_suffix(".pt"), h["tables"]), "cpu")
        if set(outputs[name]) != set(records):
            raise ValueError("Wrong table inventory")
        ids[name] = h["tables"]
    return outputs["controls"], outputs["pilot-test" if test else "selected"], ids


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "conditioned", "route", "challenge", "local"):
        p.add_argument(k, type=Path)
    return p


def run(a):
    torch.set_num_threads(1)
    _, graphs = inventory(a.root, a.conditioned, a.route, a.challenge)
    if a.action == "controls":
        result = controls(a.root, a.conditioned, a.route, graphs)
    else:
        if a.action == "pilot-test":
            source = pilot_folder(a.conditioned)
            stamp = PILOT
        else:
            f = read(a.root / "analysis/frozen.json")
            if f["trial"] != TRIAL or f["source"] == ORIGINAL or f["step"] != 110760:
                raise ValueError("Candidate is not a terminal R1 checkpoint")
            source = a.root / "shards/b8m"
            stamp = f["manifest"]
        snapshot, meta = sliced(graphs, source, stamp, a.local)
        result = save(a.root, a.action, snapshot, meta)
    print({k: v for k, v in result.items() if k not in ("by_set", "panels")})


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("action", choices=("controls", "pilot-test", "selected"))
    run(parser.parse_args())
