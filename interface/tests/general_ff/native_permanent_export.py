"""Compare the independent table exporter to frozen engine runs on all historical inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_nitrogen_clean as build
import native_pyramidal as audit
from field_response import common as c
from native_rank.validation import peak
from native_tables import frames
from pyramidal import replay

HISTORY = "6a959a8438e52f27ac415cffe45f120da8568b7a26a8ec17d1a0f7e917b6172b"


def measured(binary, source, dest, stamp, coords):
    deck = c.read(source / "deck.json", stamp)
    c.require(
        deck["steps"] == deck["network_calls_per_step"] == 0
        and not deck["settings"]["polarization"]
        and not deck["production"],
        "Unexpected request",
    )
    rank = deck["settings"]["permanent_rank"]
    text, proof = audit.runner.engine_case(binary, source, dest, deck["files"], 1)
    x, f, t = audit.reader.frames(dest / "frames.dump", text, len(coords), 0, rank > 0)
    np.testing.assert_allclose(x[0], coords, rtol=0, atol=1.0e-12)
    if rank:
        c.require(
            peak(t[:, 8]) < 1e-14 and peak(t[:, 1] - t[:, 7]) < 1e-10, "Unexpected polar work"
        )
    return x, f, float(t[0, 1]), proof


def prior(a):
    torch.set_num_threads(1)
    c.require(
        c.digest(a.stock) == audit.BINARY and c.digest(a.graph) == build.CLEAN, "Wrong engine"
    )
    current = c.read(a.export / "record.json", HISTORY)
    sources = a.study / "evidence/probes1"
    previous = c.read(a.study / "records/native.json", replay.NATIVE)["results"]
    graph = c.read(a.exact / "records/replay.json", build.REPLAY)["results"]
    c.require(
        current["results"].keys() == previous.keys() and len(graph) == 336, "Incomplete suite"
    )
    a.dest.mkdir()
    records = {}
    rejected = {}
    for name, r in current["results"].items():
        original = c.read(sources / name / "deck.json", r["source"])
        for mode, exe in (("stock", a.stock), ("graph", a.graph)):
            src = a.export / mode / name
            if mode not in r:
                c.require(mode == "graph" and name not in graph, "Missing request")
                continue
            if r["blocked"]:
                c.require("rejected" in r[mode] and not any(src.iterdir()), "Did not block")
                rejected[mode + "/" + name] = r[mode]["rejected"]
                continue
            path = a.dest / mode / name
            x, f, e, proof = measured(exe, src, path, r[mode]["deck"], original["initial"])
            if mode == "stock":
                rec = previous[name]
                ref = a.study / "evidence/native" / name / "frames.dump"
                stamp = rec["proof"]["dump"]
            else:
                rec = graph[name]
                ref = a.exact / "evidence/replay1" / name / "output/frames.dump"
                stamp = rec["stamp"]["dump"]
            c.require(c.digest(ref) == stamp, "Changed historical forces")
            delta = peak(
                f[0]
                - frames.single_dump(
                    ref, ("id", "x", "y", "z", *frames.FORCE), len(f[0]), step=0
                )[:, 4:]
            )
            energy = abs(rec["energy"] - e)
            c.require(max(energy, delta) < 1e-8, ("Different table", name, mode, energy, delta))
            records[mode + "/" + name] = dict(force=delta, energy=energy, proof=proof)
        if len(records) % 100 < 2:
            print(len(records))
    summary = {}
    for mode, n in (("graph", 330), ("stock", 495)):
        rows = [d for k, d in records.items() if k.startswith(mode + "/")]
        c.require(len(rows) == n and len(rejected) == 15, "Incorrect coverage")
        summary[mode] = dict(
            n=n, energy=max(v["energy"] for v in rows), force=max(v["force"] for v in rows)
        )
    print(summary)
    print(
        c.save(
            a.dest / "record.json",
            dict(
                source=HISTORY,
                program=c.digest(__file__),
                stock=audit.BINARY,
                graph=build.CLEAN,
                summary=summary,
                refused=rejected,
                records=records,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "graph", "study", "exact", "export", "dest"):
        p.add_argument(name, type=Path)
    prior(p.parse_args())
