"""Run every chemistry-free, saved-table inversion example through MolPy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_permanent_export as prior
import native_three_regression as test
import native_three_work as audit
from field_response import common as c
from native_rank.validation import bodies, peak
from permanent_export import tables, topology
from three_axis import export

ROUND = "e3ab6a890004d11cd83c651216b45b6c90363aa863cd8e8dd5bfba48b7ec79d9"


def run(a):
    torch.set_num_threads(1)
    record = c.read(a.source / "record.json", ROUND)
    c.require(
        c.digest(a.graph) == test.CLEAN
        and c.digest(a.stock) == prior.audit.BINARY
        and c.digest(a.stage / "sources.json") == record["source"],
        "Unverified executable or input",
    )
    a.dest.mkdir()
    results = {}
    for name, item in record["records"].items():
        mode, pose = name.split("-")
        raw = topology.load(a.stage / "inversion" / (pose + ".json"))
        src = a.source / name
        top, data, token = tables.read(src)
        c.require(token == record["parameters"], "Unfrozen coefficient table")
        instances, positions = export.bind(top, raw)
        start = np.concatenate(positions)
        d = audit.model(top, data, [v["template"] for v in instances], start)
        x, f, e, proof = prior.measured(
            a.graph if mode == "graph" else a.stock, src, a.dest / name, item["deck"], start
        )
        value, force = audit.physical(d, x)
        group, torque = bodies(d, x, force - f)
        diff = dict(energy=peak(value - e), group=peak(group), torque=peak(torque))
        if mode == "graph":
            diff["atom"] = peak(f - force)
        c.require(max(diff.values()) < 1.0e-5, (name, diff))
        results[name] = dict(native=proof, energy=e, errors=diff, internal=peak(f - force))
        print(name, e, max(diff.values()))
    c.require(len(results) == 8, "Missing poses")
    print(
        c.save(
            a.dest / "record.json",
            dict(
                source=ROUND,
                program=c.digest(__file__),
                references=c.digest(audit.__file__),
                records=results,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("stock", "graph", "stage", "source", "dest"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
