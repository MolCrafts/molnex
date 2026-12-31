"""Check static reference charges against intermolecular electrostatic energies."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from frozen_coulomb import PANEL
from pair_panel import digest, read, write
from penetration_eval import poses
from spherical import cross_distances
from splinter_score import AUDIT
from splinter_stats import PRIMARY, by_pair, masks

from medium.contacts import COLUMNS, prior
from reference import COULOMB

CONTROL = "9fdfcc640ecbf4dfe8bf747519a402b3877c573f1e13a779d5524cbe5856fb3c"
METHODS = ("b8m", "b8mg", "cloud")


def fixed_energy(d, a, b):
    if d.shape[1:] != (a["n"], b["n"]):
        raise ValueError("Wrong fragments")
    products = np.stack([np.outer(a[m], b[m]) for m in ("parent", "q")])
    return np.einsum("ijk,mjk->im", COULOMB / d, products)


def slow(x, a, b):
    n = a["n"]
    return np.array(
        [
            math.fsum(
                float(u) * float(v) * COULOMB / math.dist(x[i], x[n + j])
                for i, u in enumerate(a[m])
                for j, v in enumerate(b[m])
            )
            for m in ("parent", "q")
        ]
    )


def coordinates(cache, idx, block, pair, rows):
    k = pair["block"]
    file = cache / str(idx) / (str(k) + ".npz")
    if (
        pair["single"]
        or pair["archive"] != idx
        or block["n"] != len(rows)
        or block["block"] != k
        or block["pair"] != pair["left"] + "_" + pair["right"]
        or digest(file) != block["sha256"]
    ):
        raise ValueError("Changed identifier or input archive")
    with np.load(file) as f:
        labels = f["meta"]
        np.testing.assert_array_equal(
            labels[:, :3], np.column_stack([rows[t] for t in ("index", "kind", "reference")])
        )
        return f["coords"]


def process(arguments):
    a, index, stamp = arguments
    out = a.root / "dimers"
    info = read(out / "sites.json", stamp)
    tables = info["tables"]
    old = a.root / "prior/contacts"
    book = read(old / "report.json", CONTROL)
    frozen = read(a.root / "analysis/frozen.json")
    if (
        info["source"] != frozen["source"]
        or info["parent"] != book["sites"]
        or info["code"] != digest(Path(__file__).with_name("dimer_tables.py"))
    ):
        raise ValueError("Unknown charge table")
    rows, section = prior(a.scan / "analysis", index)
    meta = book["manifests"][str(index)]
    name = "scan" if index < 0 else str(index)
    file = old / (name + ".npz")
    if (
        meta["energy"] != digest(file)
        or meta["parent"] != section["file"]
        or tuple(meta["columns"]) != COLUMNS
        or meta["rows"] != len(rows)
    ):
        raise ValueError("Changed controls")
    with np.load(file) as f:
        base = f["energy"]
    result = np.empty((len(rows), 3))
    if index < 0:
        panel = read(a.scan / "probes/panel.json", PANEL)
        left = right = tables["scan"]
        tests = {j * 18 + (j + 7) % 18 for j in range(91)}
    else:
        label = f"archive-{index}.json"
        audit = read(a.external / "audit.json", AUDIT)
        blocks = read(a.external / "audit" / label, audit["files"][label])["blocks"]
        left, right = tables["prot"], tables["lig"]
        tests = {r["offset"] for r in section["examples"]}
    pointer = 0
    checks = 0
    distance_error = 0.0
    energy_error = 0.0
    parent_error = 0.0
    for j, pair in enumerate(section["pairs"]):
        l, r = left[pair["left"]], right[pair["right"]]
        stop = pointer + pair["n"]
        sub = rows[pointer:stop]
        if index < 0:
            case = panel["cases"][j]
            if pair["n"] != 18 or (case["left"], case["right"]) != (pair["left"], pair["right"]):
                raise ValueError("Changed scan")
            xyz = poses(panel["monomers"], case)
        else:
            xyz = coordinates(a.cache, index, blocks[pair["block"]], pair, sub)
        d = cross_distances(xyz, l["n"])
        distance_error = max(distance_error, float(abs(d.min((1, 2)) - sub["min_r"]).max()))
        current = result[pointer:stop]
        current[:, :2] = fixed_energy(d, l, r)
        current[:, 2] = base[pointer:stop, COLUMNS.index("cloud")]
        parent_error = max(
            parent_error,
            float(abs(current[:, 0] - base[pointer:stop, COLUMNS.index("effective")]).max()),
        )
        for offset in tests:
            if pointer <= offset < stop:
                i = offset - pointer
                energy_error = max(
                    energy_error, float(abs(slow(xyz[i], l, r) - current[i, :2]).max())
                )
                checks += 1
        pointer = stop
    if (
        not np.isfinite(result).all()
        or not np.isfinite(rows["reference"]).all()
        or pointer != len(rows)
        or parent_error > 1e-8
        or distance_error > 1e-10
        or energy_error > 1e-8
        or checks != len(tests)
        or checks != meta["checks"]
    ):
        raise ValueError("Incomplete static comparison")
    save = out / (name + ".npz")
    with save.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, energy=result)
    save.with_suffix(".tmp").replace(save)
    report = dict(
        file=digest(save),
        rows=len(rows),
        sites=stamp,
        controls=meta["energy"],
        parent_error=parent_error,
        scalar_error=energy_error,
        distance_error=distance_error,
        checks=checks,
    )
    print(name, len(rows), checks, parent_error, energy_error, flush=True)
    return report


def summarize(rows, pairs, values, mask, old):
    energy = values[mask]
    errors = energy - rows["reference"][mask, None]
    individual, used = by_pair(abs(errors), rows["pair"][mask], len(pairs))
    if len(energy) != old["n"] or int(used.sum()) != old["pairs"]:
        raise ValueError("Different analysis groups")
    means = individual.mean(0)
    np.testing.assert_allclose(
        means[[0, 2]],
        [old["stats"][k]["pair_mae"] for k in ("effective", "cloud")],
        atol=1e-10,
        rtol=0,
    )
    delta = individual[:, 1] - individual[:, 0]
    record = dict(
        n=len(energy),
        pairs=len(delta),
        pair_mae=means.tolist(),
        delta=float(delta.mean()),
        mae=abs(errors).mean(0).tolist(),
        p90=np.quantile(abs(errors), 0.90, axis=0).tolist(),
        maximum=abs(errors).max(0).tolist(),
        bias=errors.mean(0).tolist(),
        improved=int((delta < 0).sum()),
        median_delta=float(np.median(delta)),
    )
    return record, individual


def run(a):
    out = a.root / "dimers"
    stamp = digest(out / "sites.json")
    indices = list(range(-1, 10))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(process, [(a, i, stamp) for i in indices]))
    if sum(v["checks"] for v in results) != 235:
        raise ValueError("Missing independent scalar checks")
    book = read(a.root / "prior/contacts/report.json", CONTROL)
    groups = {}
    detail = {}
    for name, batch in (("scan", [-1]), ("external", range(10))):
        data, outputs, pairs = [], [], []
        for i in batch:
            rows, section = prior(a.scan / "analysis", i)
            file = out / ("scan.npz" if i < 0 else f"{i}.npz")
            if digest(file) != results[i + 1]["file"]:
                raise ValueError("Output changed")
            rows["pair"] += len(pairs)
            pairs.extend(section["pairs"])
            data.append(rows)
            with np.load(file) as z:
                outputs.append(z["energy"])
        rows = np.concatenate(data)
        output = np.concatenate(outputs)
        if (len(rows), len(pairs)) != ((1638, 91) if name == "scan" else (PRIMARY, 8793)):
            raise ValueError("Changed coverage")
        if name == "scan":
            views = [
                ("main", rows["factor"] > 0),
                ("compressed", rows["factor"] <= 0.78),
                ("far", rows["factor"] == 1.5),
            ]
        else:
            views = [(k, v) for k, v in masks(rows, pairs) if k in book[name]]
        for label, mask in views:
            record, individual = summarize(rows, pairs, output, mask, book[name][label])
            groups[name + "/" + label] = record
            if label == "main":
                second = np.array(
                    [
                        e.mean(0)
                        for e in np.split(
                            abs(output - rows["reference"][:, None]),
                            np.cumsum([p["n"] for p in pairs])[:-1],
                        )
                    ]
                )
                np.testing.assert_allclose(individual, second, rtol=0, atol=1e-10)
                detail[name] = [
                    dict(pair=i, n=p["n"], mae=e.tolist())
                    for i, (p, e) in enumerate(zip(pairs, second, strict=True))
                ]
                print(name, record)
        if name == "external" and {k for k, _ in views} != set(book[name]):
            raise ValueError("Missing stratum")
    write(out / "pairs.json", detail)
    report = dict(
        source=read(out / "sites.json")["source"],
        sites=stamp,
        previous=CONTROL,
        methods=METHODS,
        checks=results,
        groups=groups,
        pairs=digest(out / "pairs.json"),
        code=digest(Path(__file__)),
    )
    write(out / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "scan", "external", "cache"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
