"""Check novel copy counts and an NH2 inversion on the exact exported bytes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_permanent_export as replay
from field_response import common as c
from native_rank.validation import bodies, peak
from permanent_export import coordinates, tables, topology

EXAMPLES = "d88f4f4937dd2b80744cfb4622ecafe9eca5e31ae1433779a8f9559628e62e73"
STAGE = "19efc31f43b0b65d4e4850d7b343e5ec70ce347380c1fdbd2f4d6788b3164707"


def one(a, tag, book, name, stamp):
    source = a.data / tag / name
    engine, pose = name.split("-")
    binary = a.stock if engine == "stock" else a.graph
    path = a.stage / "examples" / (pose + ".json")
    case = topology.load(path)
    top, params, token = tables.read(source)
    mapping, positions = coordinates.bind(top, case)
    deck = c.read(source / "deck.json", stamp)
    c.require(
        deck["parameters"] == token == book["summary"]["parameters"]
        and deck["instances"] == mapping
        and engine == deck["engine"],
        "Invalid template",
    )
    src = [params["tables"][t["graph"]] for t in mapping]
    detail = dict(
        molecules={str(i): v for i, v in enumerate(src)},
        source=src,
        initial=np.concatenate(positions),
        settings=top.flags,
        profile="gas22",
    )
    x, f, value, proof = replay.measured(
        binary, source, a.dest / tag / name, stamp, detail["initial"]
    )
    e, force = replay.audit.geometric(detail, x)
    group, tau = bodies(detail, x, f - force)
    diff = dict(energy=peak(e - value), force=peak(group), torque=peak(tau))
    atom = peak(force - f)
    if engine == "graph" or top.rank == 0:
        diff["atom"] = atom
    c.require(max(diff.values()) < 1e-5, (tag, name, diff))
    return dict(proof=proof, energy=value, atom=atom, errors=diff), f


def assess_examples(a):
    torch.set_num_threads(1)
    c.require(
        c.digest(a.stock) == replay.audit.BINARY and c.digest(a.graph) == replay.build.CLEAN,
        "Wrong native engine",
    )
    record = c.read(a.data / "record.json", EXAMPLES)
    staged = c.read(a.stage / "sources.json", STAGE)
    c.require(
        record["source"] == STAGE
        and all(c.digest(a.stage / k) == v for k, v in staged["files"].items()),
        "Not the verified exporter",
    )
    a.dest.mkdir()
    results = {}
    forces = {}
    for tag, book in record["results"].items():
        results[tag] = {}
        for name, stamp in book["exports"].items():
            data, f = one(a, tag, book, name, stamp)
            results[tag][name] = data
            forces[tag, name] = f
    c.require(len(forces) == 40, "Incomplete switch matrix")
    maxima = {
        k: max(r["errors"].get(k, 0) for entries in results.values() for r in entries.values())
        for k in ("energy", "force", "torque", "atom")
    }
    limits = {}
    for j in (1, 2):
        tag = f"rank{j}"
        new = tag + "-nh2"
        for pose in ("plane", "bent", "inverted", "copies"):
            name = "graph-" + pose
            delta = results[new][name]["energy"] - results[tag][name]["energy"]
            response = peak(forces[new, name] - forces[tag, name])
            c.require(
                response > 1.0e-5
                and (abs(delta) < 1.0e-10 if pose == "plane" else abs(delta) > 1.0e-5),
                ("Missing response", tag, name, delta, response),
            )
            limits[tag + "-" + pose] = dict(energy=delta, force=response)

        def change(pose):
            return limits[tag + "-" + pose]["energy"]

        c.require(change("bent") * change("inverted") < 0, "Wrong amplitude parity")
    print(maxima, limits)
    print(
        c.save(
            a.dest / "record.json",
            dict(
                source=EXAMPLES,
                program=c.digest(__file__),
                native=c.digest(replay.__file__),
                results=results,
                maximum=maxima,
                changes=limits,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "graph", "stage", "data", "dest"):
        p.add_argument(name, type=Path)
    assess_examples(p.parse_args())
