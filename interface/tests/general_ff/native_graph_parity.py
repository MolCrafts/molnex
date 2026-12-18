"""Replay unmodified AMOEBA keywords on the isolated binary, independent of graph conversion."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch

import native_graph_frame as graph
from field_response import common as c
from offline import outputs
from split_readout.kernel import checked

ENGINE = "ec5cdf3110c18d4f3db20b73af8738b7485acd6c7b8a84fa7263136daf57cb86"


def run(a):
    torch.set_num_threads(1)
    tested = c.read(a.root / "records/engine.json", ENGINE)
    checked(tested["signature"] == graph.signature(a.root, a.binary), "Changed graph binary")
    records = {}
    a.work.mkdir()
    for tag, prior in tested["records"].items():
        src = a.suite / tag
        checked(c.digest(src / "inference.json") == prior["source"], "Different input suite")
        with tempfile.TemporaryDirectory(dir=a.work) as tmp:
            tmp = Path(tmp)
            ready = tmp / "stock"
            outputs.compact(src, ready)
            info, deck = outputs.readback(ready)
            params = c.read(ready / "parameters.json", deck["parameters"])
            checked(
                c.digest(src / "system.prm") == deck["files"]["system.prm"]
                and "multipole-mnx" not in (ready / "system.prm").read_text()
                and info["graph_calls_per_step"] == deck["network_calls_per_step"] == 0,
                "Nonstock control",
            )
            dest = tmp / "run"
            text, proof = graph.runner.engine_case(a.binary, ready, dest, deck["files"], 1)
            x, f, t = graph.reader.frames(
                dest / "frames.dump", text, len(params["initial"]), 0, True
            )
            receipt = a.work / tag
            receipt.mkdir()
            for k in ("log.lammps", "frames.dump"):
                (dest / k).rename(receipt / k)
            records[tag] = dict(
                engine=proof,
                source=prior["source"],
                prm=deck["files"]["system.prm"],
                thermo=t[0].tolist(),
            )
            if len(records) % 10 == 0:
                print(len(records), tag)
    print(
        c.save(
            a.root / "records/parity.json",
            dict(source=ENGINE, records=records, program=c.digest(__file__)),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "suite", "binary", "work"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
