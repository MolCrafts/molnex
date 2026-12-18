"""Compare graph-only charges across all non-training UUIDs at source abundance."""

from __future__ import annotations

import argparse
import itertools
import multiprocessing
from pathlib import Path

import h5py
import numpy as np
import torch
from census_all import inventory
from coverage_report import categories, read_all
from coverage_scores import items
from large_data import verified
from profile_direct import combine

from packed import sha
from reference import COULOMB, DEBYE, points
from report import paired, summarize
from routed.message import ARMS
from routed.review_routes import frozen
from train import read_json, save_json
from unseen import source_table
from verify_permanent import single_esp

MODELS = {}
METHODS = ("mbis", "b7s", "b7e")
DTYPE = np.dtype(
    [
        ("uid", "S32"),
        ("scores", "f8", (3, 3)),
        ("max_abs_q", "f8", (2,)),
        ("rmse_q", "f8", (2,)),
        ("drift", "f8", (2,)),
    ]
)


def measure(x, z, q, src, choices):
    """A separate dense Coulomb evaluation, with source single_esp as the reference."""
    dipole = q @ x + src["dipole"].sum(0)
    charges = torch.stack([q, *choices], dim=1)
    dip = (charges.T @ x - dipole).norm(dim=1) * DEBYE
    parts = []
    for scale in (1.6, 2.0):
        p = torch.from_numpy(points(z.tolist(), x.numpy(), (scale,), count=40, phase=0.521))
        target = single_esp(
            x,
            p,
            z,
            src["shell_population"],
            src["shell_inverse_width"],
            src["dipole"],
            src["quadrupole"],
        )
        observed = (COULOMB / (p[:, None, :] - x[None]).norm(dim=2)) @ charges
        parts.append((observed - target[:, None]).square().mean(0).sqrt())
    return torch.stack((parts[0], dip, parts[1]), 1).numpy()


@torch.inference_mode()
def score(task):
    h5, rows = task
    graphs = []
    with h5py.File(h5) as f:
        for item, _, _ in rows:
            graphs.append(source_table(item[1:], f))
    b = combine([v[0] for v in graphs])
    q = torch.stack([MODELS[k](b, grouped=True) for k in ARMS], 1)
    data = np.empty(len(rows), dtype=DTYPE)
    if not torch.isfinite(q).all():
        raise ValueError("Invalid charge prediction")
    for i, ((item, _, _), g, charges) in enumerate(
        zip(rows, graphs, q.split(b["n"].tolist()), strict=True)
    ):
        _, uid, _, _, net, n, _ = item
        _, x, _, target, src, _ = g
        drift = (charges.sum(0) - net).abs().numpy()
        if drift.max() > 1e-10 or len(charges) != n:
            raise ValueError(f"Charge failure {uid}")
        scores = measure(x, g[0]["z"], target, src, charges.T)
        dev = (charges - target[:, None]).square().mean(0).sqrt().numpy()
        data[i] = uid, scores, charges.abs().amax(dim=0).numpy(), dev, drift
    if not np.isfinite(data["scores"]).all():
        raise ValueError("Nonfinite electrostatics")
    return data


def run(root, scale, source, workers):
    models, files = frozen(root)
    MODELS.update({arm: models[arm] for arm in ARMS})
    manifest = scale / "coverage/manifest.json"
    book = read_json(manifest)
    dest = root / "analysis/coverage"
    dest.mkdir(parents=True, exist_ok=True)
    inputs = dict(
        catalogue=sha(manifest),
        models=files,
        code=sha(Path(__file__)),
        methods=list(METHODS),
        columns=["esp_1.6", "dipole_D", "esp_2.0"],
    )
    spec = dest / "settings.json"
    if spec.exists() and read_json(spec) != inputs:
        raise ValueError("Mismatched partial results")
    if not spec.exists():
        save_json(inputs, spec)
    checks = {}
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for i, meta in enumerate(inventory(scale)):
            part = verified(manifest.parent, f"{i}.tsv.gz", book["parts"][str(i)])
            path = dest / f"{i}.npz"
            status = path.with_suffix(".json")
            if status.exists():
                record = read_json(status)
                if record["settings"] != sha(spec) or record["file"] != sha(path):
                    raise ValueError("Stale partial result")
            else:
                h5 = verified(source / f"mbis-{i}", meta["hdf5"], meta["hdf5_sha256"])
                tasks = ((h5, r) for r in itertools.batched(items(part, i), 32))
                blocks = []
                for j, c in enumerate(pool.imap(score, tasks)):
                    blocks.append(c)
                    if j % 256 == 0:
                        print(i, j * 32 + len(c), flush=True)
                joined = np.concatenate(blocks)
                if len(joined) != book["counts"][i]:
                    raise ValueError("Missing rows")
                np.savez_compressed(path, results=joined)
                save_json(dict(file=sha(path), settings=sha(spec)), status)
            checks[str(i)] = sha(path)
            print("completed", i, flush=True)
    save_json(dict(**inputs, parts=checks), dest / "manifest.json")


def combine_reports(root, scale):
    meta, data = read_all(scale)
    folder = root / "analysis/coverage"
    book = read_json(folder / "manifest.json")
    if (
        any(book["models"][k] != v for k, v in meta["models"].items())
        or book["catalogue"] != sha(scale / "coverage/manifest.json")
        or book["methods"] != list(METHODS)
        or book["columns"] != meta["columns"]
    ):
        raise ValueError("Scale baseline changed")
    loaded = []
    for i in range(8):
        with np.load(verified(folder, f"{i}.npz", book["parts"][str(i)])) as z:
            loaded.append(z["results"])
    extra = np.concatenate(loaded)
    if extra.dtype != DTYPE or not np.array_equal(data["uid"], extra["uid"]):
        raise ValueError("Missing or reordered predictions")
    for name in ("scores", "max_abs_q", "rmse_q", "drift"):
        if not np.isfinite(extra[name]).all():
            raise ValueError("Invalid data")
    methods = {k: extra["scores"][:, j] for j, k in enumerate(METHODS)}
    for k in ("b5all_direct", "b5all_body", "b5x_body", "b5x_direct"):
        methods[k] = data["scores"][:, meta["fields"].index(k)]
    error = float(abs(methods["mbis"] - data["scores"][:, meta["fields"].index("mbis")]).max())
    if error > 1e-7 or extra["drift"].max() > 1e-10:
        raise ValueError("MBIS reference inconsistency or loss of charge")
    results = {}
    for name, mask in categories(data, meta["tags"]):
        if not mask.any():
            continue
        stats = {k: summarize(v[mask]) for k, v in methods.items()}
        entry = dict(
            molecules=int(mask.sum()),
            scaffolds=len(np.unique(data["group"][mask])),
            metrics=stats,
            max_q=extra["max_abs_q"][mask].max(0).tolist(),
            charge_rmse=extra["rmse_q"][mask].mean(0).tolist(),
        )
        if name in ("all", "neutral", "positive", "negative", "multivalent"):
            comparisons = [
                ("b7e", "b7s"),
                ("b7e", "b5all_direct"),
                ("b7s", "b5all_direct"),
                ("b7e", "b5all_body"),
                ("b7s", "b5all_body"),
            ]
            effects = np.column_stack([(methods[a] - methods[b])[mask, :2] for a, b in comparisons])
            joint = paired(effects, data["group"][mask])
            entry["paired"] = {
                a + "-minus-" + b: {
                    k: v[2 * j : 2 * j + 2] if k != "replicates" else v for k, v in joint.items()
                }
                for j, (a, b) in enumerate(comparisons)
            }
        results[name] = entry
        print(name, entry["molecules"], stats["b7e"]["mean"][:2], flush=True)
    tails = {}
    for j, k in enumerate(ARMS):
        tails[k] = {}
        for tag, values in (
            ("esp", methods[k][:, 0]),
            ("dipole", methods[k][:, 1]),
            ("max_abs_q", extra["max_abs_q"][:, j]),
        ):
            ids = np.argsort(-values, kind="stable")[:20]
            tails[k][tag] = [
                dict(
                    uid=data["uid"][i].decode(),
                    net=int(data["net"][i]),
                    n=int(data["n"][i]),
                    scores={s: y[i].tolist() for s, y in methods.items()},
                    max_q=float(extra["max_abs_q"][i, j]),
                )
                for i in ids
            ]
    save_json(
        dict(
            meta=book,
            old_manifest=sha(scale / "analysis/coverage/manifest.json"),
            max_reference_error=error,
            max_drift=extra["drift"].max(0).tolist(),
            groups=results,
            tails=tails,
        ),
        root / "analysis/coverage_report.json",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("scale", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if not args.report_only:
        run(args.root, args.scale, args.source or args.scale / "source", args.workers)
    combine_reports(args.root, args.scale)
