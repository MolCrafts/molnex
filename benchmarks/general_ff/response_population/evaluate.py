"""Geometry-independent graph inference and table replay across the historical SPICE side."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import scaffold_registry as registry
from compact_response import encoder, fit, readout
from deformation import basis, frozen, response
from field_response.common import require
from medium import shards
from nonbonded.identity import digest, read, save
from reference import DEBYE
from response_population import population

POP = "cd2294daa1247f1e4ecf741f3589344c832e5490bd8f9fd2d3db9fe88f0bbc26"
METHODS = (
    "r1",
    "r1_local",
    "r1_all",
    "prior",
    "shared_local",
    "shared_all",
    "physical_local",
    "physical_all",
)


def data(root):
    p = root / "records/population.npz"
    r = read(p.with_suffix(".json"), POP)
    require(
        r["spec"] == population.SPEC == digest(root / "evidence/spec.md")
        and r["arrays"] == digest(p)
        and registry.original(r)
        and r["program"] == "60f836db6a4b184f98dbcd3f269ea49af5c60b49de8127817aa8bb38dfe52bfa"
        and r["partition"] == registry.SPICE_PROGRAM
        and r["reader"] == "5d1a52c5e04c627382444faecac5c54fc112a2497e3a2d7f4d44db690b8ffb46"
        and r["trial"] == response.COEFFICIENTS
        and r["compact"] == readout.FITTED,
        "Changed sample",
    )
    return r["graphs"], p


def tables(g, raw, small):
    t, h = small
    r = fit.graph(g, t, h)
    b = replace(r, state=raw.numpy())
    c = replace(r, state=r.state[:, :262])
    return dict(r1=b, shared=r, physical=c)


def replay(profiles, weights, x, net, audit):
    out = {}
    worst = peak = charge = 0.0
    for name, g in profiles.items():
        gap = abs(float(g.q.sum()) - net)
        charge = max(gap, charge)
        require(gap < 1.0e-9, "Net charge")
        initial = basis.base(g, x)
        label = "r1" if name == "r1" else "prior"
        if label in out:
            np.testing.assert_array_equal(out[label], initial)
        out[label] = initial
        w = weights[name]
        if audit:
            matrix = basis.design(g, x, w)
        for arm in fit.ARMS:
            b = w[arm]
            table = response.export(g, w, b)
            update = response.corrections(table, x)
            peak = max(peak, float(np.linalg.norm(update, axis=-1).max()))
            add = update.sum(1) * DEBYE
            if audit:
                worst = max(worst, float(abs(add - matrix @ b).max()))
            out[name + "_" + arm] = initial + add
    y = np.stack([out[k] for k in METHODS], axis=1)
    require(worst < 1.0e-9 and np.isfinite(y).all(), "Bad table or replay")
    return y, (charge, worst, peak)


@torch.inference_mode()
def run(a):
    started = perf_counter()
    entries, path = data(a.root)
    small = encoder.prior(a.student)
    weights = readout.restore(a.compact)
    weights["r1"] = dict(basis.geometry(a.dev), **response.chosen(a.dev))
    net, info = shards.load(
        a.base / "shards/b8m",
        sorted({z for r in entries for z in r["z"]}),
        "quadrupole",
        expected_hash=frozen.R1,
    )
    with np.load(path, allow_pickle=False) as d:
        pos = d["coords"]
    errors = np.zeros(3)
    archive = []
    audits = Counter()
    frames = 0
    for idx, graphs, values in frozen.grouped(entries, net, 1024):
        for offset, (graph, raw, old) in enumerate(
            zip(graphs, values, encoder.joint(small, graphs), strict=True)
        ):
            r = entries[idx + offset]
            n, k, j = len(r["z"]), r["frames"], r["offset"]
            require(r["start"] == frames and r["split"] == "historical", "Order changed")
            x = pos[j : j + k * n].reshape(k, n, 3)
            verify = (idx + offset) % 128 == 0 or audits[str(r["net"])] == 0
            if verify:
                audits[str(r["net"])] += 1
            p, stats = replay(tables(graph, raw, old), weights, x, r["net"], verify)
            errors = np.maximum(errors, stats)
            archive.append(p)
            frames += k
            if len(archive) % 256 == 1:
                print(len(archive), frames, errors, round(perf_counter() - started, 1), flush=True)
    require(len(archive) == 5397 and frames == 269621, "Not all frames evaluated")
    out = a.root / "records/predictions.npy"
    np.save(out, np.concatenate(archive))
    print(
        save(
            out.with_suffix(".json"),
            dict(
                program=digest(__file__),
                source=POP,
                small=readout.FITTED,
                model=frozen.R1,
                parameters=info["retained"],
                methods=METHODS,
                arrays=digest(out),
                peak_charge=float(errors[0]),
                peak_replay=float(errors[1]),
                peak_site=float(errors[2]),
                audits=audits,
                seconds=perf_counter() - started,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "dev", "student", "compact"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
