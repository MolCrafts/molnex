"""Repeat all 18 signed 26A controls and cases using an explicitly sliced R1 reader."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cross_domain.freeze import LOCK, OUT
from native_short_range import matrix
from native_tables.export import execute
from nonbonded.identity import digest, read


def run(args):
    ref = read(args.profile / "report.json")
    if ref["selection"] != OUT:
        raise ValueError("Different dimer release")

    def generate(root, production, folder, name, x, a, b, steps, mode):
        case = args.profile / folder.name
        expect = ref["cases"][folder.name]
        deck = read(case / "deck.json", expect["deck"])
        p = read(case / "parameters.json", deck["parameters"])
        v = execute(production, read(case / "request.json"), folder)
        if any(t in v["files"] for t in ("b8m/dipole.pt", "b8m/quadrupole.pt")):
            raise ValueError("Unused head")
        new = read(folder / "parameters.json")
        errors = []
        for k, r in p["molecules"].items():
            source = new["molecules"][k]
            if set(source) != set(r):
                raise ValueError("Changed table columns")
            for key, data in r.items():
                if key in ("q", "core", "grid", "alpha", "abcd"):
                    errors.append(float(np.max(np.abs(np.asarray(data) - source[key]))))
                elif data != source[key]:
                    raise ValueError(key)
        if max(errors) > 1e-10:
            raise ValueError("Changed table")
        print(
            folder.name,
            "identical",
            v["deck"] == expect["deck"],
            "retained",
            v["retained_r1_parameters"],
            flush=True,
        )
        return digest(folder / "deck.json"), max(errors)

    matrix(args, generate, LOCK, OUT)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "root", "production", "output", "lmp"):
        p.add_argument(key, type=Path)
    p.add_argument("--lib", required=True)
    run(p.parse_args())
