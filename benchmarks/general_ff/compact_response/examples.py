"""Slice and reopen the actual graph models. Verify static generation and geometry-only replay."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from compact_response import encoder, export, subset
from deformation_native import codec
from field_response.common import require
from nonbonded.identity import digest, read, save
from permanent_export import topology
from reference import ELEMENTS

SAMPLE = "84aec15c8fa53b6ff35f0647695de06f7476a1124916eb6296decd4ebd5dacfc"


def variants():
    yield "physical", 0, "off"
    for rank in (1, 2):
        yield "physical", rank, "off"
        for arm in codec.ARMS:
            for name in encoder.VARIANTS:
                yield name, rank, arm


def check(base, top, book):
    gap = 0.0
    for (k, t), (v, h) in zip(
        top.templates.items(),
        encoder.joint(base, [t.graph for t in top.templates.values()]),
        strict=True,
    ):
        row = book["permanent"][k]
        gap = max(gap, float(abs(v[:, 1] - row["q"]).max()))
        if top.rank:
            gap = max(gap, float(abs(v[:, 2 : 2 + encoder.RANK[top.rank]] - row["coeff"]).max()))
    require(gap < 1.0e-10, "Prior mismatch")
    return gap


def verify_export(dest, top, model, w, mode):
    path = dest / "subset.pt"
    stamp = subset.write(path, model, w, mode)
    restored, other, meta = subset.load(path, stamp)
    expected = export.generate(top, model, w, meta)
    actual = export.generate(top, restored, other, meta)
    require(expected == actual, "Reload changed table")
    token = export.write(dest / "table", actual)
    _, book, updates = export.read(dest / "table")
    require(book == actual and bool(updates) == (mode != "off"), "Table replay")
    return restored, other, book, token, stamp


@torch.inference_mode()
def run(a):
    source = read(a.example / "examples.json", SAMPLE)
    config = read(a.example / "rank2.json")
    request = read(a.example / "poses.json", source["inputs"])
    a.dest.mkdir(parents=True)
    output = {}
    base = encoder.prior(a.student)
    for variant, rank, mode in variants():
        name = f"{variant}-{rank}-{mode}"
        dest = a.dest / name
        dest.mkdir()
        spec = dict(config, permanent_rank=rank)
        save(dest / "topology.json", spec)
        top = topology.decode(spec)
        model, w = subset.select(a.student, a.root, top.elements, rank, variant, mode)
        full, z = subset.select(a.student, a.root, ELEMENTS, rank, variant, mode)
        whole = subset.state_count(full, z)
        net, c, book, table, stamp = verify_export(dest, top, model, w, mode)
        gap = check(base, top, book)
        decks = {}
        for active in (False, True) if mode != "off" else (False,):
            key = "on" if active else "off"
            decks[key] = export.output(dest / "table", request, dest / key, on=active)
        samples = []
        for _ in range(7):
            start = perf_counter(), process_time()
            repeat = export.generate(top, net, c, book["meta"])
            samples.append([(perf_counter() - start[0]) * 1e3, (process_time() - start[1]) * 1e3])
            require(repeat == book, "Unstable single-pass inference")
        budget = book["meta"]["budget"]
        require(
            whole["combined"] - budget["combined"] == (len(ELEMENTS) - len(top.elements)) * 256
            and book["graphs"] == 3
            and len(request["instances"]) == 4
            and not book["network_calls_per_step"],
            "Subset accounting",
        )
        output[name] = dict(
            whole=whole,
            meta=book["meta"],
            archive=stamp,
            table=table,
            decks=decks,
            peak=gap,
            bytes=(dest / "subset.pt").stat().st_size,
            median_ms=np.median(samples, axis=0).tolist(),
        )
        print(
            name, budget["combined"], whole["combined"], gap, output[name]["median_ms"], flush=True
        )
    print(
        save(
            a.dest / "examples.json",
            dict(
                program=digest(__file__),
                export=digest(export.__file__),
                subset=digest(subset.__file__),
                parent=SAMPLE,
                entries=output,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "student", "example", "dest"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
