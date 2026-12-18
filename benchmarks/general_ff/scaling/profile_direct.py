"""Isolate the cost of rank-0 preparation for many different topologies on CPU."""

from __future__ import annotations

import argparse
import csv
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import scaffold_registry as registry
from chemistry import features, mapped_mol
from packed import packed_graph, sha
from predict import graph, load_model
from train import read_json, save_json


def gather(root, limit=128):
    """Use one member of each of the first distinct training scaffolds. Never read targets."""
    chosen = {}
    groups = set()
    for line in (root / "split.tsv").read_text().splitlines():
        uid, group, flag, *_ = line.split()
        native = registry.eligible(group, registry.FIT)
        if flag != "0" or native is None or native in groups:
            continue
        chosen[uid] = group
        groups.add(native)
        if len(chosen) == limit:
            break
    out = []
    with (root / "source/mbis-0/index.csv").open() as f:
        for r in csv.DictReader(f):
            uid = r["uuid"]
            if uid not in chosen:
                continue
            smiles = r["mapped_isomeric_smiles"]
            if not registry.matches(mapped_mol(smiles), chosen[uid]):
                raise ValueError("Invalid scaffold")
            out.append(dict(uid=uid, smiles=smiles, group=chosen.pop(uid)))
            if not chosen:
                break
    if len(out) != limit or len(groups) != limit:
        raise ValueError("Not enough training graphs")
    return out


def parse(records):
    result = []
    for r in records:
        mol = mapped_mol(r["smiles"])
        result.append(graph([a["atomic_number"] for a in mol.atoms], features(mol)))
    return result


def combine(graphs):
    lengths = [len(g["z"]) for g in graphs]
    offsets = np.cumsum([0] + lengths[:-1]).tolist()

    def concat(key):
        if key in ("equivalent", "pairs"):
            return torch.cat([g[key] + offset for g, offset in zip(graphs, offsets, strict=True)])
        return torch.cat([g[key] for g in graphs])

    g = packed_graph(*(concat(k) for k in ("node", "edge", "pairs", "formal", "equivalent")))
    g["z"] = concat("z")
    g["owner"] = torch.repeat_interleave(torch.arange(len(graphs)), torch.tensor(lengths))
    g["n"] = torch.tensor(lengths)
    g["mask"] = torch.ones(len(g["z"]), dtype=torch.bool)
    g["net"] = torch.stack([v["formal"].sum().long() for v in graphs])
    return g


def timing(fn, n, warm=2):
    samples = []
    for i in range(n + warm):
        start = time.perf_counter_ns()
        fn()
        end = time.perf_counter_ns()
        if i >= warm:
            samples.append(1e-6 * (end - start))
    median, high = np.quantile(samples, [0.5, 0.95])
    return dict(p50_ms=float(median), p95_ms=float(high), runs=n)


def write(ids, charges, destination):
    with destination.open("w") as f:
        f.write("uid\tindex\tcharge_e\n")
        f.writelines(
            f"{key}\t{i}\t{v:.17g}\n" for (key, i), v in zip(ids, charges.tolist(), strict=True)
        )


@torch.inference_mode()
def run(records, path, repeats=15):
    t = time.perf_counter_ns()
    model, tag = load_model(path)
    cold = (time.perf_counter_ns() - t) * 1e-6
    if tag != "b5":
        raise ValueError("Expected a B5 model")
    graphs = parse(records)
    batch = combine(graphs)
    ids = [
        (r["uid"], i + 1) for r, g in zip(records, graphs, strict=True) for i in range(len(g["z"]))
    ]
    hidden = [model.encoder(g) for g in graphs]
    h = model.encoder(batch)

    def direct(graphs):
        return torch.cat([model.direct(g) for g in graphs])

    individual = direct(graphs)
    packed = model.direct(batch)
    by_components = batch["formal"].new_zeros(len(records)).index_add(0, batch["owner"], packed)
    diff = float((individual - packed).abs().max())
    drift = float((by_components - batch["net"]).abs().max())
    if not torch.isfinite(packed).all() or diff > 1e-10 or drift > 1e-10:
        raise ValueError("Packed graph mismatch")

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "charge.tsv"

        def serial():
            write(ids, direct(parse(records)), dest)

        def batched():
            write(ids, model.direct(combine(parse(records))), dest)

        stages = {
            "parse": lambda: parse(records),
            "join": lambda: combine(graphs),
            "serial_encoder": lambda: [model.encoder(g) for g in graphs],
            "serial_head": lambda: [
                model.charges(g, y) for g, y in zip(graphs, hidden, strict=True)
            ],
            "serial_infer": lambda: direct(graphs),
            "packed_encoder": lambda: model.encoder(batch),
            "packed_head": lambda: model.charges(batch, h),
            "packed_infer": lambda: model.direct(batch),
            "tsv": lambda: write(ids, packed, dest),
            "serial_total": serial,
            "packed_total": batched,
        }
        timings = {}
        for key, fn in stages.items():
            timings[key] = timing(fn, repeats)
            print(key, timings[key], flush=True)
        restored = np.loadtxt(dest, skiprows=1, usecols=[2])
        np.testing.assert_array_equal(restored, packed.numpy())
    return dict(
        model=sha(path),
        first_load_ms=cold,
        timings=timings,
        parity=diff,
        drift=drift,
        graphs=len(graphs),
        atoms=len(ids),
        edges=len(batch["edge"]),
        nodes=batch["z"].unique().tolist(),
        threads=torch.get_num_threads(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        timing_scope=(
            "Warm chemistry from mapped SMILES through charge-only TSV, one CPU thread. "
            "No MD or coordinate projection."
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("arm", choices=("b5x", "b5all"))
    args = cli.parse_args()
    torch.set_num_threads(1)
    folder = args.root / "analysis"
    catalogue = folder / "distinct-training.json"
    if not catalogue.exists():
        save_json(gather(args.root), catalogue)
    rows = read_json(catalogue)
    report = run(rows, args.root / "runs" / args.arm / "model.pt")
    report["catalogue"] = sha(catalogue)
    save_json(report, folder / f"unique-{args.arm}.json")
