"""Replay dimer outputs from the standalone CLI, with only engine files present."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch

from cross_domain.freeze import LOCK, OUT
from native_short_range import frames, verify
from native_switches import run_engine
from nonbonded.identity import digest, read, save
from nonbonded.pair_check import check


def inspect(args):
    matrix = read(
        args.study / "dimer/report.json",
        "afa913103febeaa4077eb64c62508175c8dca80485e5104625ae7e8583f1f66e",
    )
    if digest(args.lmp) != matrix["engine"]:
        raise ValueError("Unexpected engine")
    cases = {}
    for name in ("pair", "polar"):
        folder = args.path / name
        signed = read(folder / "inference.json")
        if signed["graphs"] != 1 or signed["copies"] != 2 or signed["elements"] != [1, 8]:
            raise ValueError("Graph reuse")
        mutual = name == "polar"
        spec, p, files = verify(folder, signed["deck"], mutual, LOCK, OUT)
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            log = run_engine(folder, work, files, args.lmp, args.lib)
            s = frames(work / "frames.dump", log, len(p["initial"]), spec["steps"], mutual)
            values = check(p, *s, True)
            if any(v > matrix["limits"][k] for k, v in values["metrics"].items()):
                raise ValueError(values)
        cases[name] = dict(deck=signed["deck"], metrics=values)
    return dict(engine=matrix["engine"], cases=cases)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "path", "out", "lmp"):
        p.add_argument(key, type=Path)
    p.add_argument("--lib", required=True)
    args = p.parse_args()
    print(save(args.out, inspect(args)))
