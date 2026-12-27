"""Generate a pair of fixed water tables and matched liquid inputs offline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from liquid_check import audit
from liquid_check import system as water
from native_rank import selection
from native_tables import frames
from nonbonded.identity import digest, read, save
from polar_liquid import matched, validation
from rank_box import export
from rank_cost import decks

SPEC = "8a6d4faa004a7494073c95fdaacb496c89f61a9223b35b6b507151e9ea1901d4"
PARENT = "c51d0ab0633a1921165a3998028ccdc36301f8904e06e36139ef579802e403dd"
WEIGHTS = "433d13835d7072e299e15f43edb2c1fc0d7dded21f03df7a5d68bd9243fc8b82"
MODES = ("S", "P")


def inputs(source):
    path = source / "inputs/matched"
    proof = read(source / "evidence/matched.json", PARENT)
    h = matched.inputs(source)
    if (
        proof["source"] != matched.INDEX
        or proof["records"] != digest(source / "records/matched.npz")
        or proof["geometry"] != validation.GEOMETRY
        or proof["program"] != digest(Path(matched.__file__))
    ):
        raise ValueError("Wrong reference trajectories")
    for name, row in h["cases"].items():
        if any(digest(path / name / k) != v for k, v in row["files"].items()):
            raise ValueError("Changed reference inputs")
    with np.load(source / "records/geometry.npz", allow_pickle=False) as f:
        geometry = dict(f)
    return path, h, geometry


def tables(root, weights, source):
    torch.set_num_threads(1)
    if digest(root / "evidence/spec.md") != SPEC or selection.READOUTS["60A"] != WEIGHTS:
        raise ValueError("Different protocol")
    path, h, coords = inputs(source)
    base = root / "inputs"
    base.mkdir()
    records = {}
    common = None
    for mode in MODES:
        folder = base / mode
        req = dict(decks.sample(coords["initial"], "r2-" + mode), short_range="60A")
        info = export.execute(weights, req, folder)
        d = read(folder / "deck.json", info["deck"])
        p = read(folder / "parameters.json", d["parameters"])
        if (
            p["frozen"] != WEIGHTS
            or p["base"] != selection.R1
            or p["polarization"] != (mode == "P")
            or not p["penetration"]
            or p["permanent_rank"] != 2
            or d["mesh"] != [64, 8]
            or d["network_calls_per_step"]
            or info["graph_calls_per_step"]
            or info["graphs"] != 1
            or info["copies"] != water.N
            or d["atoms"] != water.N * 3
            or d["atom_types"] != 2
            or d["molecules"] != water.N
            or d["curves"] != 3
            or any(digest(folder / k) != v for k, v in d["files"].items())
        ):
            raise ValueError("Unexpected export")
        t = p["templates"]["water"]
        if t["z"] != [8, 1, 1] or t["type_id"] != [1, 2, 2] or t["tinker"] != [1, 2, 3]:
            raise ValueError("Wrong monomer order")
        audit.close(t["q"], h["q"], 1.0e-12)
        fields = {k: t[k] for k in ("z", "q", "core", "grid", "coeff", "recipe", "frames")}
        if common is not None and fields != common:
            raise ValueError("Mismatched permanent moments")
        common = fields
        for seed in water.SEEDS:
            frames.check_start(folder / "system.data", path / str(seed) / "system.data")
        program = (path / "137" / "system.in").read_text()
        if mode == "S":
            program = program.replace("include mpole polar bond", "include mpole bond")
        if (
            program.split("compute parts")[0].strip()
            != (folder / "system.in").read_text().split("neighbor")[0].strip()
        ):
            raise ValueError("Changed pair settings")
        (folder / "rigid.in").write_text(program)
        records[mode] = dict(
            inference=digest(folder / "inference.json"),
            program=digest(folder / "rigid.in"),
            q=t["q"],
        )
        print(mode, records[mode], flush=True)
    print(
        save(
            base / "index.json",
            dict(
                spec=SPEC,
                parent=PARENT,
                geometry=validation.GEOMETRY,
                source=matched.INDEX,
                weights=WEIGHTS,
                records=records,
                program=digest(Path(__file__)),
                helpers={
                    m.__name__: digest(Path(m.__file__))
                    for m in (selection, decks, export, matched)
                },
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "weights", "source"):
        p.add_argument(key, type=Path)
    tables(**vars(p.parse_args()))
