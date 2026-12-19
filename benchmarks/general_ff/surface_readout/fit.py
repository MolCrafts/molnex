"""Solve F and JF from the exact declared fit subset. Only graph descriptors enter the heads."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from axis_support import census
from field_response import common as c
from field_response.common import require
from molecular_anchor import data, graph
from molecular_anchor import operator as op
from native_quadrupole import projection
from recorded_sources import sources_for
from surface_readout import calibrate, grid, linear

CALIBRATION = "67325fab63edcaf915bab32bdf5bf5ddb50d4f5b65c1bfde781477d5983a5cc4"
SUPERVISION = "d4ea4ade9d3c3f019aadc9f222c0deeaf86dd1ca86266073a84829fca5d72635"


def signature(code=c.digest):
    return dict(
        program=code(__file__),
        pilot=CALIBRATION,
        calibration=calibrate.signature(code),
        supervision=SUPERVISION,
        origin=graph.TRAIN,
        loss=list(linear.LABELS),
        shells=list(grid.TRAIN),
        penalty=op.L2,
    )


def train_batch(sources, stats, train, samples):
    records = []
    for tag in train:
        item = sources[tag]
        sm = data.build(item, stats)
        parts = linear.components(item, samples[tag], sm, train[tag])
        records.append((linear.compress(parts), sm.features, sm.components))
    scale = np.sqrt(np.mean([g[:, -1, -1] for g, _, _ in records], axis=0))
    return records, scale


def train_head(tasks, scale, mode):
    start = perf_counter()
    g = linear.normal(tasks, scale, mode)
    now = perf_counter()
    w, record = linear.solve(g)
    loss = np.mean([linear.slices(t, w) for t in tasks], axis=0)
    observed = linear.weights(scale, mode) ** 2 @ loss
    require(abs(record["data"] - observed) < 1.0e-8, "Packed and original objectives differ")
    record.update(
        compressed=now - start,
        solve=perf_counter() - now,
        scale=scale.tolist(),
        rmse=np.sqrt(loss).tolist(),
        verified=float(observed),
    )
    return w, record


def export(sources, stats, weights):
    tables = {}
    rng = np.random.default_rng(11007)
    error = derivative = 0.0
    for tag, item in sources.items():
        parent, x, h, eq = item
        sm = data.build(item, stats)
        variants = {}
        for name, w in weights.items():
            row, count = grid.deploy((parent, h, eq), stats, w)
            gap = float(abs(sm.emit(sm.raw(w, False)) - np.asarray(row["coeff"])).max())
            err = census.native_error(projection.render(row, x), x, rng)
            require(
                gap < 1e-10
                and err < 1e-6
                and row["q"] == parent["q"]
                and row["grid"] == parent["grid"]
                and count < w.size,
                "Deployment did not match training",
            )
            variants[name] = dict(
                coeff=row["coeff"], weights=count, moments=op.measured(row, x).tolist()
            )
            error = max(error, gap)
            derivative = max(derivative, err)
        tables[tag] = variants
        if len(tables) % 64 == 0:
            print("export", len(tables), error, derivative, flush=True)
    return tables, dict(derivative=derivative, slice=error)


def locked(root, pin):
    d = c.read(root / "records/predictions.json", pin)
    f = root / "records/weights.npz"
    require(
        d["signature"] == signature(sources_for(root / "records/predictions.json"))
        and c.digest(f) == d["weights"]
        and not d["production"]
        and len(d["tables"]) == sum(graph.COUNT.values()),
        "Unverified fit",
    )
    with np.load(f, allow_pickle=False) as z:
        weights = {k: z[k] for k in linear.MODES}
        stats = {k: z[k] for k in ("mean", "scale", "counts")}
    return d, weights, stats


def run(root, anchors, contacts, prior):
    proof = c.read(root / "records/calibration.json", CALIBRATION)
    require(
        proof["signature"]
        == calibrate.signature(sources_for(root / "records/calibration.json"))
        and proof["compiler"] == dict(graphs=1, breaks=0)
        and len(proof["probes"]) == 6,
        "Required validation missing",
    )
    sources, stats, train = data.load(anchors, contacts, prior)
    samples = grid.load(root, "fit", SUPERVISION, train)
    t0 = perf_counter()
    tasks, scale = train_batch(sources, stats, train, samples)
    high = perf_counter()
    print("prepared", len(tasks), scale, high - t0, flush=True)
    weights = {}
    report = {}
    for mode in linear.MODES:
        weights[mode], report[mode] = train_head(tasks, scale, mode)
        print(mode, report[mode], flush=True)
    start = perf_counter()
    tables, audit = export(sources, stats, weights)
    audit.update(batch=high - t0, export=perf_counter() - start)
    f = root / "records/weights.npz"
    require(not f.exists(), "Previous fit")
    np.savez(f, **stats, **weights)
    print(
        c.save(
            root / "records/predictions.json",
            dict(
                weights=c.digest(f),
                signature=signature(),
                train=report,
                audit=audit,
                tables=tables,
                production=False,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "anchors", "contacts", "prior"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
