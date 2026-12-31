"""Final-only diagnostics at source abundance. No extrapolation to independent QM."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import multiprocessing as mp
from pathlib import Path

import h5py
import numpy as np
import torch

from census_all import inventory
from large_data import SPLIT_ALL, verified
from packed import sha
from reference import ELEMENTS
from scale_held import MODELS, batch
from scale_report import frozen
from train import read_json, save_json

METHODS = ("mbis", "b5x_body", "b5all_body", "b5x_direct", "b5all_direct", "b5x_full", "b5all_full")
TAGS = ("historic", "other0", "seen_in_0", "absent_from_0")
DTYPE = np.dtype(
    [
        ("uid", "S32"),
        ("group", "S64"),
        ("net", "i2"),
        ("n", "i2"),
        ("tag", "u1"),
        ("qm", "?"),
        ("elements", "u2"),
        ("q_rmse", "f8", (2,)),
        ("scores", "f8", (len(METHODS), 3)),
    ]
)


def items(path, i):
    with gzip.open(path, "rt") as f:
        for line in f:
            u, s, g, q, n, e, tag, overlap = line.split()
            if len(u) != 32 or len(g) != 64:
                raise ValueError("Nonstandard UUID or scaffold")
            yield [i, u, s, g, int(q), int(n), int(e)], TAGS.index(tag), bool(int(overlap))


def score_chunk(task):
    h5, rows = task
    part = [r[0] for r in rows]
    try:
        out = batch((h5, part))
    except Exception as exc:
        for row in part:
            try:
                batch((h5, [row]))
            except Exception as cause:
                raise ValueError(f"Unable to score {row[1]}") from cause
        raise RuntimeError("Batch and single-graph evaluation disagree") from exc
    data = np.empty(len(out), dtype=DTYPE)
    with h5py.File(h5) as f:
        for i, ((item, tag, qm), r) in enumerate(zip(rows, out, strict=True)):
            if item[1] != r["uid"] or item[3] != r["group"]:
                raise ValueError("Misaligned output")
            z = f[r["uid"] + "/atomic_numbers"][:, 0]
            mask = sum(1 << ELEMENTS.index(int(v)) for v in np.unique(z))
            data[i] = (
                r["uid"],
                r["group"],
                r["net"],
                r["n"],
                tag,
                qm,
                mask,
                [r["q_rmse"][m] for m in ("b5x", "b5all")],
                [r["scores"][k] for k in METHODS],
            )
    if not np.isfinite(data["scores"]).all() or not np.isfinite(data["q_rmse"]).all():
        raise ValueError("Nonfinite metrics")
    return data


def compute(root, source, workers):
    models, digests = frozen(root)
    MODELS.update(models)
    folder = root / "coverage"
    manifest = folder / "manifest.json"
    book = read_json(manifest)
    verified(Path(__file__).parent, "coverage_panel.py", book["code"])
    if book["selection"] != SPLIT_ALL or sum(book["counts"]) != 643430:
        raise ValueError("Unexpected split")
    dest = root / "analysis/coverage"
    dest.mkdir(parents=True, exist_ok=True)
    spec = dict(
        models=digests,
        panel=sha(manifest),
        code=sha(Path(__file__)),
        fields=METHODS,
        q_rmse=["b5x", "b5all"],
        columns=["esp_1.6", "dipole_D", "esp_2.0"],
        elements=ELEMENTS,
        tags=TAGS,
    )
    marker = dest / "settings.json"
    if marker.is_file():
        import json

        if read_json(marker) != json.loads(json.dumps(spec)):
            raise ValueError("Incompatible partial coverage report")
    else:
        save_json(spec, marker)
    order = hashlib.sha256()
    output = {}
    with mp.get_context("fork").Pool(workers) as pool:
        for i, src in enumerate(inventory(root)):
            path = verified(folder, f"{i}.tsv.gz", book["parts"][str(i)])
            part = dest / f"{i}.npz"
            record = dest / f"{i}.json"
            if record.is_file():
                status = read_json(record)
                if status["run"] != sha(marker) or sha(part) != status["part"]:
                    raise ValueError("Stale partial report")
                with np.load(part) as z:
                    data = z["results"]
            else:
                h5 = verified(source / f"mbis-{i}", src["hdf5"], src["hdf5_sha256"])
                tasks = ((h5, b) for b in itertools.batched(items(path, i), 32))
                blocks = []
                for j, block in enumerate(pool.imap(score_chunk, tasks)):
                    blocks.append(block)
                    if j % 256 == 0:
                        print("scored", i, j * 32 + len(block), flush=True)
                data = np.concatenate(blocks)
                np.savez_compressed(part, results=data)
                save_json(dict(run=sha(marker), part=sha(part)), record)
            if data.dtype != DTYPE or len(data) != book["counts"][i]:
                raise ValueError(f"Missing records in {i}")
            output[str(i)] = sha(part)
            for uid in data["uid"]:
                order.update(bytes(uid) + b"\n")
            print("complete", i, len(data), flush=True)
    if order.hexdigest() != book["order"]:
        raise ValueError("Wrong coverage order")
    save_json(dict(**spec, parts=output, order=book["order"]), dest / "manifest.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--sources", type=Path)
    cli.add_argument("--workers", type=int, default=24)
    args = cli.parse_args()
    torch.set_num_threads(1)
    compute(args.root, args.sources or args.root / "source", args.workers)
