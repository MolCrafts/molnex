"""One frozen B5-all table per fragment, scored on the locked scans and Splinter."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from splinter_score import AUDIT, DTYPE, MODELS

from frozen_coulomb import BASIS, PANEL
from pair_panel import SCALES, digest, read, write
from spherical import GRID, METHODS, SITES, cross_distances, evaluate, slow

REFERENCES = "f05e137b1892b30ee4e20b6846c2d68f9b7651b02447727b652995c5bf8be1cf"
SCHEMA = np.dtype(
    [
        ("index", "i4"),
        ("pair", "i4"),
        ("kind", "i1"),
        ("min_r", "f8"),
        ("factor", "f8"),
        ("reference", "f8"),
        ("energy", "f8", (len(METHODS),)),
    ]
)


def poses(mons, pair):
    a = mons[pair["left"]]
    b = mons[pair["right"]]
    return np.array(
        [
            np.concatenate(
                [a["left"][s["pose"]], np.array(b["right"][s["pose"]]) + [s["shift"], 0.0, 0.0]]
            )
            for s in pair["scans"]
        ]
    )


def save(root, name, data, pairs, **checks):
    if not (
        len(data) == sum(p["n"] for p in pairs)
        and (np.diff(data["index"]) > 0).all()
        and np.isfinite(data["energy"]).all()
        and np.isfinite(data["reference"]).all()
    ):
        raise ValueError("Inconsistent energy block")
    path = root / f"{name}.npz"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, rows=data)
    if path.exists() and digest(path) != digest(tmp):
        raise ValueError("Results differ from existing array")
    os.replace(tmp, path)
    manifest = root / f"{name}.json"
    write(
        manifest,
        dict(
            sites=SITES,
            methods=METHODS,
            pairs=pairs,
            count=len(data),
            file=digest(path),
            code=digest(Path(__file__)),
            kernel=digest(Path(__file__).with_name("spherical.py")),
            **checks,
        ),
    )
    return digest(manifest)


def scan(root):
    panel = read(root / "probes/panel.json", PANEL)
    table = read(root / "analysis/sites.json", SITES)["tables"]["scan"]
    records = read(root / "dimer.json", REFERENCES)
    source = read(root / "density.json", records["density"])
    if (
        records["panel"] != PANEL
        or records["basis"] != BASIS
        or records["code"] != digest(Path(__file__).with_name("frozen_coulomb.py"))
        or len(records["files"]) != 91
        or len(source["densities"]) != 78
    ):
        raise ValueError("Inconsistent independent reference")
    for name, m in source["densities"].items():
        if digest(root / "density" / (name + ".npz")) != m["hash"]:
            raise ValueError("Changed isolated density")
    data = np.empty(91 * 18, dtype=SCHEMA)
    pairs = []
    reverse = []
    diff = []
    err = 0.0
    for i, pair in enumerate(panel["cases"]):
        a, b = pair["left"], pair["right"]
        book = read(root / f"dimer/{i:02d}.json", records["files"][str(i)])
        if (
            book["pair"] != i
            or book["left"] != a
            or book["right"] != b
            or book["code"] != records["code"]
            or book["panel"] != PANEL
            or any(s != source["densities"][k]["hash"] for k, s in book["densities"].items())
        ):
            raise ValueError("Wrong density mapping")
        x = poses(panel["monomers"], pair)
        d = cross_distances(x, len(table[a]["z"]))
        chunk = data[i * 18 : i * 18 + 18]
        chunk["pair"] = i
        chunk["index"] = np.arange(i * 18, i * 18 + 18)
        chunk["energy"] = evaluate(d, table[a], table[b])
        chunk["min_r"] = d.min((1, 2))
        for j, (y, s) in enumerate(zip(book["values"], pair["scans"], strict=True)):
            if (
                s["pose"] != y["pose"]
                or s["factor"] != y["factor"]
                or s["factor"] != SCALES[j % 6]
                or s["pose"] != j // 6
                or abs(chunk["min_r"][j] - s["min_r"]) > 1e-12
                or abs(y["energy"] - sum(y["terms_Ha"]) * book["kcal_mol_Ha"]) > 1e-9
            ):
                raise ValueError("Mismatched scan")
            if y["reverse_error"] is not None:
                reverse.append(y["reverse_error"])
            if y["subtraction_error"] is not None:
                diff.append(y["subtraction_error"])
            chunk["kind"][j] = s["pose"]
            chunk["factor"][j] = s["factor"]
            chunk["reference"][j] = y["energy"]
        k = i % 18
        err = max(err, float(np.max(np.abs(chunk["energy"][k] - slow(d[k], table[a], table[b])))))
        pairs.append(dict(left=a, right=b, n=18))
    if len(reverse) != 182 or len(diff) != 12 or max(reverse + diff) > 1e-6 or err > 1e-8:
        raise ValueError((len(reverse), len(diff), err, max(reverse), max(diff)))
    key = save(
        root / "analysis",
        "scan",
        data,
        pairs,
        source=REFERENCES,
        reverse_max=max(reverse),
        subtraction_max=max(diff),
        slow_max=err,
    )
    print("scan", key, len(data), err, max(reverse), max(diff), flush=True)
    return key


def archive(task):
    root, base, cache, i = task
    book = read(root / "analysis/sites.json", SITES)
    if book["step"] != GRID:
        raise ValueError("Changed exponent grid")
    table = book["tables"]
    summary = read(base / "analysis/manifest.json", book["splinter"])
    part = base / "analysis/energies" / str(i)
    meta = read(part.with_suffix(".json"), summary["archives"][i])
    if digest(part.with_suffix(".npz")) != meta["file"] or meta["audit"] != AUDIT:
        raise ValueError("Wrong baseline source")
    audit = read(base / "audit.json", AUDIT)
    file = f"archive-{i}.json"
    blocks = read(base / "audit" / file, audit["files"][file])["blocks"]
    with np.load(part.with_suffix(".npz")) as f:
        ref = f["rows"]
    if ref.dtype != DTYPE:
        raise ValueError("Wrong baseline representation")
    count = sum(p["n"] for p in meta["pairs"] if not p["single"])
    data = np.zeros(count, dtype=SCHEMA)
    pairs = []
    samples = []
    errors = np.zeros(len(METHODS))
    delta = 0.0
    start = offset = 0
    ids = [j for j, m in enumerate(meta["pairs"]) if not m["single"]]
    # Archive 9 contains only records with a fixed single-atom ion.
    if not ids and (i != 9 or count != 0 or len(meta["pairs"]) != 463):
        raise ValueError("Unexpected empty source group")
    examples = (
        set(np.random.default_rng(137 + i).choice(ids, 16, replace=False).tolist())
        if ids
        else set()
    )
    for j, (p, block) in enumerate(zip(meta["pairs"], blocks, strict=True)):
        n = p["n"]
        old = ref[start : start + n]
        start += n
        if p["single"]:
            continue
        l, r = p["left"], p["right"]
        if (
            block["pair"] != l + "_" + r
            or block["block"] != p["block"]
            or block["n"] != n
            or not np.all(old["pair"] == j)
        ):
            raise ValueError("Wrong template mapping")
        a, b = table["prot"][l], table["lig"][r]
        path = cache / str(i) / f"{p['block']}.npz"
        if digest(path) != block["sha256"]:
            raise ValueError("Wrong coordinates")
        with np.load(path) as z:
            x = z["coords"]
            info = z["meta"]
            names = z["names"] if j in examples else None
        if not np.array_equal(
            info, np.column_stack([old[k] for k in ("index", "kind", "aug", "jun")])
        ):
            raise ValueError("Changed energy labels")
        chunk = data[offset : offset + n]
        d = cross_distances(x, len(a["z"]))
        chunk["index"] = old["index"]
        chunk["kind"] = old["kind"]
        chunk["min_r"] = d.min((1, 2))
        chunk["pair"] = len(pairs)
        chunk["reference"] = old["aug"]
        chunk["energy"] = evaluate(d, a, b)
        residual = np.max(
            np.abs(
                chunk["energy"][:, :2]
                - old["energy"][:, [MODELS.index("b5all_direct"), MODELS.index("b7s")]]
            )
        )
        delta = max(delta, float(residual), float(np.abs(chunk["min_r"] - old["min_r"]).max()))
        if j in examples:
            k = int(np.argmin(old["min_r"]))
            exact = slow(d[k], a, b)
            errors = np.maximum(errors, np.abs(chunk["energy"][k] - exact))
            samples.append(dict(name=names[k].decode(), xyz=x[k].tolist(), offset=k + offset))
        pairs.append(dict(**p, archive=i))
        offset += n
    if (
        delta > 1e-9
        or errors.max() > 1e-8
        or offset != count
        or start != len(ref)
        or len(samples) != (16 if ids else 0)
    ):
        raise ValueError((delta, errors, offset, start, len(samples)))
    key = save(
        root / "analysis/external",
        i,
        data,
        pairs,
        examples=samples,
        source=book["splinter"],
        baseline_max=delta,
        slow_max=float(errors.max()),
    )
    print("external", i, len(data), len(pairs), delta, errors.max(), flush=True)
    return i, key


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("splinter", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    (args.root / "analysis/external").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(archive, (args.root, args.splinter, args.cache, i)) for i in range(10)
        ]
        anchor = scan(args.root)
        results = dict(f.result() for f in as_completed(futures))
    write(
        args.root / "analysis/manifest.json",
        dict(scan=anchor, external=[results[i] for i in range(10)], sites=SITES),
    )
