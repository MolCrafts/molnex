"""Post-freeze source diagnostics on every non-training UUID in the 09 catalogue.

These source labels also supervise the model. They do not enter the independent
PBE0 verdict or the selection of the final snapshot.
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import torch
from census_all import inventory
from coverage_report import categories, read_all
from coverage_scores import items

from medium.batch import forward_batch
from medium.shards import load
from medium.validate_reference import checked, digest, read
from predict import laboratory
from reference import COULOMB, DEBYE, ELEMENTS, points
from report import summarize
from train import save_json
from unseen import source_table
from verify_permanent import single_esp

CATALOGUE = "5c5a9b7071fafb77b248a5d1ffe8c6f0dda03a3bfb7a6da6c61581255f77c8a4"
OLD = "aee1a96dcffffd636a5ce124c5c25c574e0367501651689346620382273dfcff"
ROUTE = "5467c814f4b498a7226bff4db829a77fec03bef6ae2c95ddb7fb0704471f97a3"
MODELS = {}
METHODS = ("mbis", "b8m", "b8m_direct", "b8m_full")
DTYPE = np.dtype(
    [
        ("uid", "S32"),
        ("scores", "f8", (4, 3)),
        ("q_rmse", "f8", (2,)),
        ("max_abs_q", "f8", (2,)),
        ("drift", "f8", (2,)),
        ("minimum", "f8"),
        ("tie", "f8"),
    ]
)


def potential(x, p, d):
    return single_esp(
        x,
        p,
        d["core"],
        d["shell_population"],
        d["shell_inverse_width"],
        d["dipole"],
        d["quadrupole"],
    )


def measure(x, z, source, q, charges, params):
    reference = q @ x + source["dipole"].sum(0)
    matrix = torch.column_stack([q, *charges.T])
    mu = matrix.T @ x
    pred = torch.cat((mu, (mu[-1] + params["dipole"].sum(0))[None]))
    dip = (pred - reference).norm(dim=1) * DEBYE
    scores = []
    for s in (1.6, 2.0):
        p = torch.from_numpy(points(z.tolist(), x.numpy(), (s,), count=40, phase=0.521))
        ref = potential(x, p, source)
        values = (COULOMB / (p[:, None] - x[None]).norm(dim=2)) @ matrix
        combined = torch.column_stack([values, potential(x, p, params)])
        scores.append((combined - ref[:, None]).square().mean(0).sqrt())
    return torch.stack((scores[0], dip, scores[1]), 1).numpy()


@torch.inference_mode()
def score(task):
    file, rows = task
    with h5py.File(file) as h5:
        records = [source_table(row[0][1:], h5) for row in rows]
    predictions = forward_batch(MODELS["b8m"], [v[0] for v in records])
    data = np.empty(len(rows), dtype=DTYPE)
    for i, ((item, _, _), record, value) in enumerate(zip(rows, records, predictions, strict=True)):
        _, uid, _, _, net, n, _ = item
        g, x, z, q, src, _ = record
        p = value["physical"]
        charges = torch.column_stack((value["effective"], p["charge"]))
        drift = (charges.sum(0) - net).abs()
        low = float(p["valence"].min())
        order = torch.argsort(g["equivalent"])
        same = g["equivalent"][order].diff() == 0
        tie = float((charges[order].diff(dim=0).abs() * same[:, None]).max()) if len(q) > 1 else 0.0
        if (
            len(q) != n
            or not drift.max() <= 1e-10
            or not low > 0
            or not tie <= 1e-10
            or not (p["shell_inverse_width"] > 0).all()
        ):
            raise ValueError("Invalid predicted parameters " + uid)
        metrics = measure(x, z, src, q, charges, laboratory(p, g, x))
        data[i] = (
            uid,
            metrics,
            (charges - q[:, None]).square().mean(0).sqrt().numpy(),
            charges.abs().max(0).values.numpy(),
            drift.numpy(),
            low,
            tie,
        )
    if not all(np.isfinite(data[k]).all() for k in DTYPE.names if k != "uid"):
        raise ValueError("Nonfinite validation record")
    return data


def verify_records(data, base, route):
    if data.dtype != DTYPE:
        raise ValueError("Wrong coverage columns")
    np.testing.assert_array_equal(data["uid"], base["uid"])
    np.testing.assert_array_equal(data["uid"], route["uid"])
    error = 0.0
    for other in (base, route):
        delta = float(np.max(abs(data["scores"][:, 0] - other["scores"][:, 0])))
        if not 0 <= delta <= 1e-7:
            raise ValueError(("Reference mismatch", delta))
        error = max(error, delta)
    if (
        not np.isfinite(data["scores"]).all()
        or data["minimum"].min() <= 0
        or data["drift"].max() > 1e-10
        or data["tie"].max() > 1e-10
    ):
        raise ValueError("Invalid saved predictions")
    return error


def part(directory, i, marker):
    with np.load(checked(directory / f"{i}.npz", marker)) as file:
        return file["results"]


@contextmanager
def validated_file(path, expected, scratch):
    """Optionally stage just one shard, verifying the actual bytes used by all workers."""
    if scratch is None:
        yield checked(path, expected)
        return
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        local = Path(work) / path.name
        shutil.copyfile(path, local)
        yield checked(local, expected)


def run(root, scale, route, source, workers, scratch=None):
    start = time.perf_counter()
    frozen = read(root / "analysis/frozen.json")
    model, header = load(root / "shards/b8m", ELEMENTS, "joint", expected_hash=frozen["manifest"])
    if header["source"] != frozen["source"]:
        raise ValueError("Model changed")
    MODELS["b8m"] = model
    base = read(checked(scale / "analysis/coverage/manifest.json", OLD))
    controls = read(checked(route / "analysis/coverage/manifest.json", ROUTE))
    catalogue = read(checked(scale / "coverage/manifest.json", CATALOGUE))
    index = inventory(scale)
    out = root / "coverage"
    out.mkdir(exist_ok=True)
    settings = dict(
        code=digest(Path(__file__)),
        model=frozen["source"],
        catalogue=CATALOGUE,
        physical=OLD,
        effective=ROUTE,
        methods=list(METHODS),
        columns=base["columns"],
    )
    marker = out / "settings.json"
    if marker.exists() and read(marker) != settings:
        raise ValueError("Wrong partial records")
    save_json(settings, marker)
    parts = {}
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for i, m in enumerate(index):
            key = str(i)
            roster = checked(scale / f"coverage/{i}.tsv.gz", catalogue["parts"][key])
            npz = out / f"{i}.npz"
            path = out / f"{i}.json"
            if path.exists():
                record = read(path)
                if record["settings"] != digest(marker) or record["file"] != digest(npz):
                    raise ValueError("Invalid partial results")
            else:
                data = []
                with validated_file(
                    source / f"mbis-{i}" / m["hdf5"], m["hdf5_sha256"], scratch
                ) as file:
                    rows = itertools.batched(items(roster, i), 24)
                    for j, block in enumerate(pool.imap(score, ((file, p) for p in rows)), 1):
                        data.append(block)
                        if j % 256 == 0:
                            print(i, j * 24, round(time.perf_counter() - start, 1), flush=True)
                merged = np.concatenate(data)
                if len(merged) != catalogue["counts"][i]:
                    raise ValueError("Incomplete shard")
                error = verify_records(
                    merged,
                    part(scale / "analysis/coverage", i, base["parts"][key]),
                    part(route / "analysis/coverage", i, controls["parts"][key]),
                )
                np.savez_compressed(npz, results=merged)
                record = dict(
                    file=digest(npz),
                    count=len(merged),
                    settings=digest(marker),
                    control_error=error,
                )
                save_json(record, path)
                del data, merged
            parts[key] = record["file"]
            print("complete", i, record["count"], record["control_error"], flush=True)
    save_json(dict(**settings, parts=parts), out / "manifest.json")


def report(root, scale, route):
    out = root / "coverage"
    data = read(out / "manifest.json")
    ctrl = read(checked(route / "analysis/coverage/manifest.json", ROUTE))
    checked(scale / "analysis/coverage/manifest.json", OLD)
    meta, base = read_all(scale)
    if (
        data["model"] != read(root / "analysis/frozen.json")["source"]
        or data["code"] != digest(Path(__file__))
        or tuple(data["methods"]) != METHODS
        or data["physical"] != OLD
        or data["effective"] != ROUTE
        or ctrl["methods"] != ["mbis", "b7s", "b7e"]
        or data["catalogue"] != CATALOGUE
    ):
        raise ValueError("Changed provenance")

    def collect(directory, manifest):
        return np.concatenate([part(directory, i, manifest["parts"][str(i)]) for i in range(8)])

    medium = collect(out, data)
    other = collect(route / "analysis/coverage", ctrl)
    error = verify_records(medium, base, other)
    methods = {k: medium["scores"][:, j] for j, k in enumerate(METHODS)}
    for k in ("b5all_direct", "b5all_full"):
        methods[k] = base["scores"][:, meta["fields"].index(k)]
    for k in ("b7s", "b7e"):
        methods[k] = other["scores"][:, ctrl["methods"].index(k)]
    groups = {}
    for name, m in categories(base, meta["tags"]):
        if not m.any():
            continue
        groups[name] = dict(
            n=int(m.sum()),
            statistics={k: summarize(v[m]) for k, v in methods.items()},
            q_rmse=summarize(medium["q_rmse"][m]),
            maximum_charge=summarize(medium["max_abs_q"][m]),
            minimum_valence=float(medium["minimum"][m].min()),
            drift=float(medium["drift"][m].max()),
            tie=float(medium["tie"][m].max()),
        )
    save_json(
        dict(manifest=digest(out / "manifest.json"), control_error=error, groups=groups),
        out / "report.json",
    )
    print(
        "source only",
        len(medium),
        error,
        {k: np.round(v["mean"][:2], 5).tolist() for k, v in groups["all"]["statistics"].items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "scale", "route", "source"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--scratch", type=Path, help="Optional local storage for one input file")
    p.add_argument("--summarize-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not a.summarize_only:
        run(a.root, a.scale, a.route, a.source, a.workers, a.scratch)
    report(a.root, a.scale, a.route)
