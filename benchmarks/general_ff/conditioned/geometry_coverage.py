"""Reference-geometry and graph-only static charges against the same held MBIS records."""

from __future__ import annotations

import argparse
import itertools
import multiprocessing
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from census_all import inventory
from coverage_report import read_all
from coverage_scores import items

from conditioned.table import infer, load_model
from conditioned.train_adapter import SELECTION
from export_system import B8M
from medium.broad import CATALOGUE, METHODS, part, potential, validated_file
from medium.scaffold_summary import DIAGNOSTIC, collapsed, describe, masks, split, unique_index
from medium.validate_reference import checked, digest, panels, read
from reference import COULOMB, DEBYE, ELEMENTS, points
from train import save_json
from unseen import source_table

PARENT_COVER = "32520af542526c4e1e2982edadb586004728aacbe18a4b8eced2b47c14cd3d82"
DTYPE = np.dtype(
    [
        ("uid", "S32"),
        ("scores", "f8", (2, 2)),
        ("drift", "f8"),
        ("tie", "f8"),
        ("rms_correction", "f8"),
        ("delta_max", "f8"),
        ("q_max", "f8"),
        ("atomic_rmse", "f8", (2,)),
    ]
)
MODEL = {}


@torch.inference_mode()
def score(task):
    file, rows = task
    with h5py.File(file) as store:
        data = [source_table(row[0][1:], store) for row in rows]
    outputs, _ = infer(MODEL["one"], [dict(r[0], x=r[1]) for r in data])
    result = np.empty(len(rows), dtype=DTYPE)
    for i, (row, sample, (q, q0)) in enumerate(zip(rows, data, outputs, strict=True)):
        _, uid, _, _, net, n, _ = row[0]
        graph, x, z, ref, src, _ = sample
        if not 0 < len(q) == n <= 70:
            raise ValueError("Invalid molecule size")
        probes = torch.from_numpy(points(z.tolist(), x.numpy(), (1.6,), count=40, phase=0.521))
        target = potential(x, probes, src)
        matrix = torch.column_stack((q0, q))
        esp = (COULOMB / (probes[:, None] - x[None]).norm(dim=2)) @ matrix
        dip = (matrix.T @ x - ref @ x - src["dipole"].sum(0)).norm(dim=1) * DEBYE
        metrics = torch.stack(((esp - target[:, None]).square().mean(0).sqrt(), dip), 1)
        drift = float((matrix.sum(0) - net).abs().max())
        eq = graph["equivalent"]
        order = torch.argsort(eq)
        tie = float((q[order].diff() * (eq[order].diff() == 0)).abs().max()) if len(q) > 1 else 0.0
        result[i] = (
            uid,
            metrics.numpy(),
            drift,
            tie,
            float((q - q0).square().mean().sqrt()),
            float((q - q0).abs().max()),
            float(q.abs().max()),
            (matrix - ref[:, None]).square().mean(0).sqrt().numpy(),
        )
    return result


def verify(data, previous):
    if data.dtype != DTYPE or len(data) != len(previous) or not len(data):
        raise ValueError("Changed coverage schema")
    np.testing.assert_array_equal(data["uid"], previous["uid"])
    for k in DTYPE.names[1:]:
        if not np.isfinite(data[k]).all() or (data[k] < 0).any():
            raise ValueError("Invalid statistic " + k)
    error = float(abs(data["scores"][:, 0] - previous["scores"][:, METHODS.index("b8m"), :2]).max())
    if error > 1e-8 or data["drift"].max() > 1e-10 or data["tie"].max() > 1e-10:
        raise ValueError("Charge, equivalence or parent replay mismatch")
    return error


def aggregate(data, groups):
    index, count = unique_index(groups)
    x, y = data["scores"][:, 1], data["scores"][:, 0]

    def stats(v):
        return dict(
            mean=v.mean(0).tolist(),
            p90=np.quantile(v, 0.90, axis=0).tolist(),
            p99=np.quantile(v, 0.99, axis=0).tolist(),
            maximum=v.max(0).tolist(),
        )

    return dict(
        molecules=len(data),
        scaffolds=len(count),
        molecule=describe(x, y),
        scaffold=describe(collapsed(x, index, count), collapsed(y, index, count)),
        errors=stats(x),
        graph=stats(y),
        correction=stats(data["rms_correction"]),
        atomic=stats(data["atomic_rmse"]),
        max_shift=float(data["delta_max"].max()),
        max_charge=float(data["q_max"].max()),
        drift=float(data["drift"].max()),
        tie=float(data["tie"].max()),
    )


def summarize(a, results):
    book, base = read_all(a.scale)
    if len(base) != 643430 or len(set(base["uid"])) != len(base):
        raise ValueError("Unexpected holdout")
    np.testing.assert_array_equal(results["uid"], base["uid"])
    old = {r[3].encode() for r in read(checked(a.scale / "diagnostic.json", DIAGNOSTIC))["records"]}
    for _, (_, rows) in panels(a.root / "prior", a.route, a.challenge).items():
        old.update(r["group"].encode() for r in rows)
    panel = read(checked(a.root / "probes/selection.json", SELECTION))
    new = {r["group"].encode() for r in panel["records"]}
    if len(new) != 528:
        raise ValueError("Changed panel")
    keep = split(base, book["tags"], old, new)
    sections = {}
    for prefix, valid in (("whole", np.ones(len(base), bool)), ("excluding_panels", keep)):
        groups = [
            *masks(base),
            *((f"net_{int(q)}", base["net"] == q) for q in np.unique(base["net"])),
        ]
        for key, choice in groups:
            idx = valid & choice
            if idx.any():
                sections[prefix + "/" + key] = aggregate(results[idx], base["group"][idx])
        total = sections[prefix + "/all"]
        print(
            prefix,
            total["molecules"],
            total["scaffolds"],
            total["molecule"]["candidate"],
            total["scaffold"]["mean_delta"],
            flush=True,
        )
    return sections


def run(a):
    start = time.perf_counter()
    root = a.root
    frozen = read(root / "analysis/frozen.json")
    old = root / "prior/coverage"
    previous = read(checked(old / "manifest.json", PARENT_COVER))
    if previous["methods"] != list(METHODS) or previous["model"] != frozen["parents"]["b8m2"]:
        raise ValueError("Wrong graph baseline")
    net, _ = load_model(a.weights, ELEMENTS, B8M, frozen["source"], frozen["key"], frozen["step"])
    MODEL["one"] = net
    catalogue = read(checked(a.scale / "coverage/manifest.json", CATALOGUE))
    dest = root / "coverage"
    dest.mkdir(exist_ok=True)
    settings = dict(
        program=digest(Path(__file__)),
        adapter=digest(Path(__file__).with_name("adapter.py")),
        helper=digest(Path(__file__).with_name("table.py")),
        manifest=PARENT_COVER,
        source=frozen["source"],
        selection=SELECTION,
        catalogue=CATALOGUE,
        columns=["esp_1.6", "dipole_D"],
        methods=["b8m", "b8mg"],
    )
    marker = dest / "settings.json"
    if marker.exists() and read(marker) != settings:
        raise ValueError("Changed run")
    save_json(settings, marker)
    settings_sha = digest(marker)
    files = {}
    mirror = []
    results = []
    meta = inventory(a.scale)
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        for i, m in enumerate(meta):
            roster = checked(a.scale / f"coverage/{i}.tsv.gz", catalogue["parts"][str(i)])
            npz = dest / f"{i}.npz"
            manifest = dest / f"{i}.json"
            prev = part(old, i, previous["parts"][str(i)])
            if manifest.exists():
                cached = read(manifest)
                if cached["settings"] != settings_sha:
                    raise ValueError("Bad shard metadata")
                array = part(dest, i, cached["file"])
            else:
                with validated_file(
                    a.source / f"mbis-{i}" / m["hdf5"], m["hdf5_sha256"], a.scratch
                ) as path:
                    tasks = ((path, b) for b in itertools.batched(items(roster, i), 24))
                    chunks = []
                    for j, values in enumerate(pool.imap(score, tasks), 1):
                        chunks.append(values)
                        if j % 512 == 0:
                            print(i, j * 24, round(time.perf_counter() - start, 2), flush=True)
                array = np.concatenate(chunks)
                verify(array, prev)
                np.savez_compressed(npz, results=array)
                save_json(dict(settings=settings_sha, file=digest(npz), count=len(array)), manifest)
                del chunks
            if len(array) != catalogue["counts"][i]:
                raise ValueError("Incomplete shard")
            mirror.append(verify(array, prev))
            files[str(i)] = digest(npz)
            results.append(array)
            print(
                "shard",
                i,
                len(array),
                mirror[-1],
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    save_json(dict(**settings, parts=files), dest / "manifest.json")
    data = np.concatenate(results)
    groups = summarize(a, data)
    save_json(
        dict(
            manifest=digest(dest / "manifest.json"),
            controls=mirror,
            groups=groups,
            workers=a.workers,
            elapsed=time.perf_counter() - start,
        ),
        dest / "report.json",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "scale", "route", "challenge", "source", "weights"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--scratch", type=Path)
    cli.add_argument("--workers", type=int, default=16)
    torch.set_num_threads(1)
    run(cli.parse_args())
