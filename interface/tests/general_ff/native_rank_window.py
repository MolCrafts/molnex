"""Check all 18 gas14 switches outside the default finite range in native LAMMPS."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_rank_probe
from native_rank import contact, export, fixtures, selection, validation
from nonbonded.identity import digest, save


def samples():
    water = fixtures.cases()["water"][0]
    other = dict(water, xyz=(np.asarray(water["xyz"]) + [12.35, 0.2, 0.1]).tolist())
    for cfg in fixtures.switches():
        req = dict(cfg, molecules=[water, other], steps=0)
        try:
            selection.decode(req)
        except ValueError as e:
            if "finite" not in str(e) and "cutoff" not in str(e):
                raise
        else:
            raise ValueError("Default accepted distances above 12 A")
        yield fixtures.name(cfg), dict(req, profile="gas14")


def check(a):
    torch.set_num_threads(1)
    if (
        digest(a.binary) != native_rank_probe.SERIAL
        or digest(a.root / "evidence/window.md") != contact.SPEC
    ):
        raise ValueError("Wrong input or binary")
    target = a.root / "trial" / a.tag
    target.mkdir()
    records = {}
    for name, req in samples():
        src = target / name
        out = target / (name + "-out")
        plan = export.execute(a.weights, req, src)
        sha = digest(src / "inference.json")
        params, x, f, t = native_rank_probe.engine(src, out, a.binary, sha)
        if (
            params["profile"] != plan["profile"]
            or plan["profile"] != "gas14"
            or plan["graphs"] != 1
        ):
            raise ValueError(name)
        comp = validation.compare(params, x, f, t, 0)
        if not 12 < comp["maximum_A"] < 14:
            raise ValueError(name)
        records[name] = dict(
            source=sha,
            dump=digest(out / "frames.dump"),
            log=digest(out / "log.lammps"),
            comparison=comp,
        )
    if len(records) != 18:
        raise ValueError("Missing branch")
    print(
        save(
            target / "index.json",
            dict(
                binary=native_rank_probe.SERIAL,
                program=digest(Path(__file__)),
                spec=contact.SPEC,
                records=records,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("tag")
    check(p.parse_args())
