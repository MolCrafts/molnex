"""Single-thread CPU benchmark of exact, offline specialization on the mixed fixture."""

from __future__ import annotations

import argparse
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from chemistry import features, mapped_mol
from overlay import overlay
from predict import graph, load_model, specialize
from reference import ELEMENTS
from specialize import extract
from train import read_json, save_json


def timed(fn, steps=30, warm=4):
    timings = []
    for i in range(warm + steps):
        start = time.perf_counter_ns()
        fn()
        end = time.perf_counter_ns()
        if i >= warm:
            timings.append((end - start) * 1e-6)
    return dict(
        samples=steps, p50_ms=float(np.median(timings)), p95_ms=float(np.quantile(timings, 0.95))
    )


@torch.no_grad()
def run(root, arm, mixture, destination):
    source = root / "runs" / arm / "model.pt"
    request = read_json(mixture / "direct.json")
    elements = set(request["atom_types"].values())
    start = time.perf_counter()
    net, _ = load_model(source)
    first = next(iter(request["components"]))

    def make(smiles):
        mol = mapped_mol(smiles)
        return graph([a["atomic_number"] for a in mol.atoms], features(mol))

    net(make(first["smiles"]))
    cold = 1e3 * (time.perf_counter() - start)
    folder = destination / "subset"
    start = time.perf_counter()
    metadata = extract(source, folder, elements)
    extract_ms = 1e3 * (time.perf_counter() - start)
    sub_path = folder / "model.pt"
    sub, _ = load_model(sub_path)
    only = specialize(net, ELEMENTS)
    order = [r["smiles"] for r in request["components"]] * 20
    unique = list(dict.fromkeys(order))
    graphs = [make(s) for s in unique]
    indices = [unique.index(s) for s in order]

    def all_instances():
        return torch.cat([net(graphs[i])["charge"] for i in indices])

    def templates(fn):
        values = [fn(g) for g in graphs]
        return torch.cat([values[i] for i in indices])

    def full(g):
        return net(g)["charge"]

    def use_sub(g):
        return sub(g)

    def use_only(g):
        return only(g)

    ref = all_instances()
    modes = {
        "full_per_instance": all_instances,
        "full_per_template": lambda: templates(full),
        "direct_per_template": lambda: templates(net.direct),
        "saved_direct_all_columns": lambda: templates(use_only),
        "saved_direct_reduced_columns": lambda: templates(use_sub),
    }
    results = {}
    for name, call in modes.items():
        q = call()
        torch.testing.assert_close(q, ref, atol=1e-10, rtol=0)
        results[name] = dict(**timed(call), max_difference=float((q - ref).abs().max()))
    writes = {}
    for tag, path, mode in (
        ("direct", source, "direct"),
        ("project", source, "project"),
        ("project_body", source, "project_body"),
        ("specialized", sub_path, "direct"),
    ):

        def write(path=path, mode=mode):
            with tempfile.TemporaryDirectory() as stage:
                overlay(
                    mixture / "original/system.data",
                    mixture / (mode + ".json"),
                    path,
                    Path(stage) / "system",
                )

        writes[tag] = timed(write, steps=20, warm=2)
    return dict(
        network=metadata,
        first_load_and_one_graph_ms=cold,
        build_and_save_ms=extract_ms,
        model_only=results,
        instances=len(order),
        unique=len(unique),
        full_export_39_atoms=writes,
        threads=torch.get_num_threads(),
        peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        note="Warm CPU. Includes reassembly. Export includes load and cleanup.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm")
    p.add_argument("mixture", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    summary = run(args.root, args.arm, args.mixture, args.destination)
    save_json(summary, args.destination / "performance.json")
    print(summary)
