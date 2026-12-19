"""One graph-only table per scaffold. Read only the enabled element and head files."""

from __future__ import annotations

import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import torch

from medium.shards import OPTIONS, load, names
from medium.validate_reference import PANELS, arguments, checked, digest, panels
from predict import graph
from reference import ELEMENTS
from routed.review_routes import frozen
from train import atomic_save, read_json, save_json


def charge_checks(q, record, g):
    if q.shape != (len(record["z"]),) or not torch.isfinite(q).all():
        raise ValueError("Invalid charges")
    tie = 0.0
    labels = g["equivalent"]
    for index in torch.unique(labels):
        values = q[labels == index]
        tie = max(tie, float(values.max() - values.min()))
    error = abs(float(q.sum()) - record["net"])
    if max(tie, error) > 1e-10:
        raise ValueError("Charge or graph symmetry failure " + record["uid"])
    return max(tie, error)


def inspect(v, record, g):
    p = v["physical"]
    if not all(torch.isfinite(t).all() for t in p.values()):
        raise ValueError("Nonfinite physical output")
    population = p["shell_population"]
    if (
        not (p["valence"] > 0).all()
        or not (p["shell_inverse_width"] > 0).all()
        or (population < 0).any()
        or not (p["valence"] + p["charge"] > 0).all()
    ):
        raise ValueError("Nonphysical spherical site")
    torch.testing.assert_close(g["z"] - population.sum(1), p["charge"], rtol=0, atol=1e-10)
    return max(
        charge_checks(q, record, g) for q in [p["charge"], *(v[k] for k in v if k != "physical")]
    )


def compare(full, part, profile, hidden=None):
    want = {"joint": {"effective", "physical"}, "effective": {"effective"}}.get(
        profile, {"physical"}
    )
    if set(part) != want:
        raise ValueError("Incorrect readout")
    errors = []
    if "effective" in want:
        errors.append((full["effective"] - part["effective"]).abs().max())
    if "physical" in want:
        keys = {
            "point": {"charge"},
            "response": {"charge", "hidden"},
            "dipole": {"charge", "coefficients"},
            "quadrupole": {"charge", "coefficients"},
        }.get(profile, set(full["physical"]))
        if set(part["physical"]) != keys:
            raise ValueError("Unexpected physical fields")
        for k in keys:
            if k == "coefficients" and profile == "cloud":
                if part["physical"][k].shape != (len(full["physical"][k]), 0):
                    raise ValueError("Cloud still computes higher moments")
                continue
            x = hidden if k == "hidden" else full["physical"][k]
            y = part["physical"][k]
            if k == "coefficients" and profile == "dipole":
                x = x[:, :2]
            if x.shape != y.shape:
                raise ValueError("Different tensor shape")
            errors.append((x - y).abs().max())
    value = float(torch.stack(errors).max())
    if not 0 <= value <= 1e-10:
        raise ValueError((profile, value))
    return value


def book_records(books):
    return {r["uid"]: r for _, records in books.values() for r in records}


def write_file(folder, name, data, meta):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + ".pt")
    atomic_save(data, path)
    summary = dict(panels=PANELS, tables=digest(path), molecules=len(data), **meta)
    save_json(summary, folder / (name + ".json"))
    return summary


@torch.inference_mode()
def baseline(books, route, folder):
    models, hashes = frozen(route)
    tables = {}
    deviation = 0
    start = time.perf_counter()
    for uid, r in book_records(books).items():
        g = graph(r["z"], r["graph"])
        tab = dict(physical=models["b5all"](g), b7s=models["b7s"](g), b7e=models["b7e"](g))
        deviation = max(deviation, inspect(tab, r, g))
        tables[uid] = tab
    return write_file(
        folder,
        "baselines",
        tables,
        dict(sources=hashes, error=deviation, seconds=time.perf_counter() - start),
    )


def subset_only(weights, elements, profile, stamp, local):
    files = names(elements, profile)
    with tempfile.TemporaryDirectory(dir=local) as td:
        path = Path(td)
        for file in ("manifest.json", "manifest.sha256", *files):
            (path / file).hardlink_to(weights / file)
        model, meta = load(path, elements, profile, expected_hash=stamp)
    if list(meta["used"]) != files or meta["profile"] != model.profile:
        raise ValueError("Incorrect read set or task")
    return model, meta


@torch.inference_mode()
def sliced(records, source, stamp, dest, local):
    started = time.perf_counter()
    tables = {}
    groups = defaultdict(list)
    for r in records.values():
        groups[tuple(sorted(set(r["z"])))].append(r)
    summary = dict(combinations=len(groups), checks=0, by_set={}, charge_error=0, max_error=0)
    with tempfile.TemporaryDirectory(dir=local) as td:
        local = Path(td)
        weights = local / "source"
        shutil.copytree(source, weights)
        full, header = load(weights, ELEMENTS, "joint", expected_hash=stamp)
        summary["source"] = header["source"]
        summary["manifest"] = stamp
        for i, (elements, batch) in enumerate(sorted(groups.items())):
            graphs = {r["uid"]: graph(r["z"], r["graph"]) for r in batch}
            results = {}
            for r in batch:
                uid = r["uid"]
                tab = full(graphs[uid], reference=True)
                summary["charge_error"] = max(summary["charge_error"], inspect(tab, r, graphs[uid]))
                tables[uid] = tab
            for profile in OPTIONS:
                part, meta = subset_only(weights, elements, profile, stamp, local)
                errors = []
                for uid, g in graphs.items():
                    v = part(g, reference=True)
                    errors.append(
                        compare(
                            tables[uid],
                            v,
                            profile,
                            full.core.encoder(g) if profile == "response" else None,
                        )
                    )
                    if profile == "joint":
                        tables[uid] = v
                summary["max_error"] = max(summary["max_error"], max(errors))
                summary["checks"] += len(errors)
                results[profile] = dict(
                    retained=meta["retained"],
                    bytes=meta["bytes"],
                    loaded=sorted(meta["used"]),
                    maximum=max(errors),
                )
                del part
            summary["by_set"][",".join(map(str, elements))] = dict(
                examples=len(batch), profiles=results
            )
            if (i + 1) % 10 == 0 or i + 1 == len(groups):
                print(
                    i + 1,
                    len(tables),
                    round(time.perf_counter() - started, 2),
                    summary["max_error"],
                    flush=True,
                )
    if set(tables) != set(records) or summary["checks"] != len(records) * len(OPTIONS):
        raise ValueError("Missing deployment checks")
    summary["seconds"] = time.perf_counter() - started
    return write_file(dest, "selected", tables, summary)


def candidate(root, records, local):
    frozen = read_json(root / "analysis/frozen.json")
    source = root / "shards/b8m"
    book = read_json(checked(source / "manifest.json", frozen["manifest"]))
    if (
        frozen["source"] != book["source"]
        or frozen["key"] != book["key"]
        or frozen["training"]["steps"] != book["step"]
    ):
        raise ValueError("Invalid publication record")
    return sliced(records, source, frozen["manifest"], root / "analysis", local)


if __name__ == "__main__":
    p = arguments()
    p.add_argument("action", choices=("baseline", "candidate"))
    p.add_argument("--local", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    books = panels(a.root, a.route, a.challenge)
    if a.action == "baseline":
        summary = baseline(books, a.route, a.root / "analysis")
    else:
        summary = candidate(a.root, book_records(books), a.local)
    print({k: v for k, v in summary.items() if k not in ("by_set", "panels")})
