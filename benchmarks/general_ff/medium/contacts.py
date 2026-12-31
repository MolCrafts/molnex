"""Transfer of fixed effective, physical and screened site tables to frozen dimers."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from frozen_coulomb import PANEL
from pair_panel import SCALES, digest, read, write
from penetration_eval import REFERENCES, poses
from penetration_report import records
from spherical import GRID, SITES, cross_distances, evaluate, slow
from splinter_score import AUDIT
from splinter_stats import PRIMARY, by_pair, masks

MANIFEST = "5a2a01145560bbe5a79b12ce9ef22c89333d37f2a9f01e0b86913a42766e3040"
REPORT = "94e3e489963e334237ea5be5c2a1180e0a537af5b1822410726dc9ecf1ecc763"
COLUMNS = ("direct", "effective", "shells", "valence", "cloud")
BASE = ("b5all", "b7s", "full", "valence", "native")


def kernel(t):
    # The second point-charge argument of the 15 kernel is named after its old control.
    # This adapter only renames that argument in memory. No stored record is relabeled.
    if "b7s" in t:
        raise ValueError("Ambiguous charge table")
    return dict(t, b7s=t["effective"])


def prior(folder, index):
    book = read(folder / "manifest.json", MANIFEST)
    if index < 0:
        return records(folder / "scan", book["scan"])
    return records(folder / f"external/{index}", book["external"][index])


def process(task):
    out, previous, base, cache, site_hash, index = task
    begin = time.perf_counter()
    table = read(out / "sites.json", site_hash)["tables"]
    old, info = prior(previous / "analysis", index)
    energies = np.empty_like(old["energy"])
    if index < 0:
        if info["source"] != REFERENCES or len(old) != 1638:
            raise ValueError("Different scan")
        panel = read(previous / "probes/panel.json", PANEL)
        left = right = table["scan"]
        audit = None
        checks = {j * 18 + (j + 7) % 18 for j in range(91)}
    else:
        audit = read(base / "audit.json", AUDIT)
        name = f"archive-{index}.json"
        blocks = read(base / "audit" / name, audit["files"][name])["blocks"]
        left, right = table["prot"], table["lig"]
        checks = {v["offset"] for v in info["examples"]}
        if len(checks) != (16 if len(old) else 0):
            raise ValueError("Missing sample")
    offset = 0
    gap = 0.0
    residual = 0.0
    count = 0
    for j, pair in enumerate(info["pairs"]):
        a, b = kernel(left[pair["left"]]), kernel(right[pair["right"]])
        n = pair["n"]
        end = offset + n
        source = old[offset:end]
        if index < 0:
            case = panel["cases"][j]
            if (pair["left"], pair["right"]) != (case["left"], case["right"]) or n != 18:
                raise ValueError("Different scan mapping")
            xyz = poses(panel["monomers"], case)
        else:
            k = pair["block"]
            block = blocks[k]
            path = cache / str(index) / (str(k) + ".npz")
            if (
                block["block"] != k
                or block["n"] != n
                or digest(path) != block["sha256"]
                or block["pair"] != pair["left"] + "_" + pair["right"]
                or pair["archive"] != index
                or pair["single"]
            ):
                raise ValueError("Invalid dimer mapping")
            with np.load(path) as z:
                xyz = z["coords"]
                labels = z["meta"]
            np.testing.assert_array_equal(
                labels[:, :3], np.column_stack([source[k] for k in ("index", "kind", "reference")])
            )
        d = cross_distances(xyz, len(a["z"]))
        residual = max(residual, float(abs(d.min((1, 2)) - source["min_r"]).max()))
        chunk = energies[offset:end]
        chunk[:] = evaluate(d, a, b)
        for sample in checks:
            if offset <= sample < end:
                k = sample - offset
                gap = max(gap, float(np.max(np.abs(chunk[k] - slow(d[k], a, b)))))
                count += 1
        offset = end
    if (
        not 0 <= gap < 1e-8
        or not 0 <= residual < 1e-10
        or offset != len(old)
        or count != len(checks)
        or not np.isfinite(energies).all()
    ):
        raise ValueError("Incomplete or inaccurate energies")
    file = out / ("scan.npz" if index < 0 else f"{index}.npz")
    tmp = file.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, energy=energies)
    if file.exists() and digest(tmp) != digest(file):
        raise FileExistsError(file)
    tmp.replace(file)
    note = dict(
        energy=digest(file),
        parent=info["file"],
        sites=site_hash,
        checks=count,
        rows=len(old),
        slow_error=gap,
        distance_error=residual,
        columns=COLUMNS,
        script=digest(Path(__file__)),
    )
    write(file.with_suffix(".json"), note)
    print(index, len(old), gap, round(time.perf_counter() - begin, 1), flush=True)
    return note


def stats(row, pairs, medium, mask):
    ref = row["reference"][mask]
    err = medium[mask] - ref[:, None]
    local = row["pair"][mask]
    individual, used = by_pair(abs(err), local, len(pairs))
    control, _ = by_pair(abs(row["energy"][mask] - ref[:, None]), local, len(pairs))
    delta = individual - control
    item = {}
    for j, tag in enumerate(COLUMNS):
        d = delta[:, j]
        item[tag] = dict(
            pair_mae=float(individual[:, j].mean()),
            baseline=float(control[:, j].mean()),
            change=float(d.mean()),
            pairs_improved=int((d < 0).sum()),
            mae=float(abs(err[:, j]).mean()),
            bias=float(err[:, j].mean()),
            p90=float(np.quantile(abs(err[:, j]), 0.9)),
            maximum=float(abs(err[:, j]).max()),
            rmse=float((err[:, j] @ err[:, j] / len(err)) ** 0.5),
        )
    return dict(
        pairs=int(used.sum()),
        n=len(ref),
        stats=item,
        cloud_minus_direct=float((individual[:, -1] - individual[:, 0]).mean()),
        better_cloud_pairs=int((individual[:, -1] < individual[:, 0]).sum()),
    )


def groups(part, rows, pairs, values, baseline):
    if part == "scan":
        cuts = [
            ("main", rows["factor"] > 0),
            ("compressed", rows["factor"] <= 0.78),
            ("far", rows["factor"] == 1.5),
        ]
        cuts.extend((f"scale_{s:.2f}", rows["factor"] == s) for s in SCALES)
        cuts.extend((f"pose_{j}", rows["kind"] == j) for j in range(3))
    else:
        cuts = [(name, m) for name, m in masks(rows, pairs) if name != "all"]
    out = {k: stats(rows, pairs, values, m) for k, m in cuts if m.any()}
    if set(out) != set(baseline):
        raise ValueError("Different strata")
    for k, b in out.items():
        old = baseline[k]
        if b["pairs"] != old["pairs"] or b["n"] != old["n"]:
            raise ValueError("Different counts")
        for current, label in zip(COLUMNS, BASE, strict=True):
            np.testing.assert_allclose(
                b["stats"][current]["baseline"], old["stats"][label]["pair_mae"], rtol=0, atol=1e-10
            )
    segment = np.cumsum([p["n"] for p in pairs])[:-1]
    second = np.mean(
        [v.mean(0) for v in np.split(abs(values - rows["reference"][:, None]), segment)], axis=0
    )
    np.testing.assert_allclose(
        second, [out["main"]["stats"][k]["pair_mae"] for k in COLUMNS], rtol=0, atol=1e-10
    )
    return out


def collect(out, previous, site_hash):
    folder = previous / "analysis"
    baseline = read(folder / "penetration.json", REPORT)
    evidence = {}
    results = {}
    for part, indices in (("scan", [-1]), ("external", range(10))):
        pairs = []
        data = []
        values = []
        for i in indices:
            file = out / ("scan.npz" if i < 0 else f"{i}.npz")
            meta = read(file.with_suffix(".json"))
            rows, info = prior(folder, i)
            if (
                meta["sites"] != site_hash
                or digest(file) != meta["energy"]
                or meta["parent"] != info["file"]
                or tuple(meta["columns"]) != COLUMNS
                or meta["script"] != digest(Path(__file__))
                or meta["slow_error"] > 1e-8
                or meta["distance_error"] > 1e-10
            ):
                raise ValueError("Stale evaluated data")
            with np.load(file) as raw:
                values.append(raw["energy"])
            rows["pair"] += len(pairs)
            data.append(rows)
            pairs.extend(info["pairs"])
            evidence[str(i)] = meta
        rows = np.concatenate(data)
        if (len(rows), len(pairs)) != ((1638, 91) if part == "scan" else (PRIMARY, 8793)):
            raise ValueError("Unexpected evaluation sizes")
        results[part] = groups(part, rows, pairs, np.concatenate(values), baseline[part])
        print(
            part,
            [
                (k, round(v["pair_mae"], 6), round(v["change"], 6))
                for k, v in results[part]["main"]["stats"].items()
            ],
            flush=True,
        )
    if sum(r["checks"] for r in evidence.values()) != 235:
        raise ValueError("Wrong independent check count")
    return dict(**results, manifests=evidence, sites=site_hash, control=REPORT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "base", "cache"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    out = args.root / "contacts"
    frozen = read(args.root / "analysis/frozen.json")
    source = digest(out / "sites.json")
    data = read(out / "sites.json", source)
    if (
        data["parent"] != SITES
        or data["source"] != frozen["source"]
        or data["manifest"] != frozen["manifest"]
        or data["grid"] != GRID
        or data["charge_error"] > 1e-10
        or data["subset_error"] > 1e-10
    ):
        raise ValueError("Inconsistent site definition")
    if not args.collect:
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [
                pool.submit(process, (out, args.previous, args.base, args.cache, source, i))
                for i in range(-1, 10)
            ]
            for f in as_completed(futures):
                f.result()
    result = collect(out, args.previous, source)
    write(out / "report.json", result)
