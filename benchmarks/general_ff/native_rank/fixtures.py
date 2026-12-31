"""Small synthetic single-point controls and rigid-body requests. No training labels."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from native_rank import export, frames, selection
from native_release import examples
from nonbonded.identity import digest, save

TURN = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])
SHIFT = np.array([1.1, -2.6, 3.4])


def molecule(s, x, shift):
    points = mp.op.transform_points(np.asarray(x, dtype=float), np.eye(3), shift)
    return dict(smiles=s, xyz=points.tolist())


def turned(items):
    """Apply the prescribed rigid motion to each molecule without changing its map."""
    return [
        dict(
            v, xyz=mp.op.transform_points(np.asarray(v["xyz"], dtype=float), TURN.T, SHIFT).tolist()
        )
        for v in items
    ]


def trihydride(symbol, bond, angle, shift):
    axial = np.sqrt((1.0 + 2.0 * np.cos(np.deg2rad(angle))) / 3.0)
    transverse = np.sqrt(1.0 - axial**2)
    x = np.zeros((4, 3))
    radial = np.array([[bond * transverse, 0.0, 0.0]])
    for i, phi in enumerate(np.arange(3) * 2 * np.pi / 3, 1):
        rotation = mp.op.axis_angle([0, 0, 1], phi)
        x[i] = mp.op.transform_points(radial, rotation, [0, 0, bond * axial])[0]
    return molecule("[" + symbol + ":1]([H:2])([H:3])[H:4]", x, shift)


def pair(first, second, l1, l2, shift):
    x = np.asarray([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3.0)
    x *= np.array([0.0, l1, l2, 1.09, 1.09])[:, None]
    return molecule(f"[C:1]([{first}:2])([{second}:3])([H:4])[H:5]", x, shift)


def cases():
    book = examples.casebook()
    ions = book["ionic-static"]["molecules"]
    water = book["water3-static"]["molecules"]
    neutral = [
        molecule(
            "[C:1](=[O:2])([H:3])[H:4]",
            [[0, 0, 0], [1.21, 0, 0], [-0.56, 0.94, 0], [-0.56, -0.94, 0]],
            [0, 0, 0],
        ),
        trihydride("N", 1.01, 107.0, [4.2, 0.05, 0.0]),
        trihydride("P", 1.42, 93.5, [0.2, 4.25, 0.15]),
        molecule(
            "[S:1]([H:2])[H:3]", [[0, 0, 0], [1.335, 0, 0], [-0.05, 1.334, 0]], [0.2, -4.18, 0.1]
        ),
    ]
    heavy = [pair("Br", "Cl", 1.94, 1.78, [0, 0, 0]), pair("I", "F", 2.13, 1.35, [5.4, 0.6, 0.1])]
    line = [
        molecule("[O:1]=[C:2]=[O:3]", [[-1.16, 0, 0], [0, 0, 0], [1.16, 0, 0]], [0.0, 3.8, 0.3]),
        water[0],
    ]
    return dict(ionic=ions, neutral=neutral, halogen=heavy, linear=line, water=water)


def switches():
    for rank, pol, cp, short in itertools.product(
        range(3), (False, True), (False, True), ("off", "27A")
    ):
        if cp or short == "off":
            yield dict(permanent_rank=rank, polarization=pol, penetration=cp, short_range=short)


def name(cfg):
    return (
        f"r{cfg['permanent_rank']}-"
        + ("P" if cfg["polarization"] else "S")
        + ("-cp" if cfg["penetration"] else "")
        + ("-27" if cfg["short_range"] == "27A" else "")
    )


def requests():
    samples = cases()
    for cfg in switches():
        suffix = name(cfg)
        for key in ("ionic", "neutral", "halogen"):
            steps = 128 if cfg["short_range"] == "27A" and key in ("ionic", "neutral") else 0
            yield key + "-" + suffix, dict(cfg, molecules=samples[key], steps=steps)
        if cfg["permanent_rank"] == 2 and cfg["penetration"] and cfg["short_range"] == "27A":
            for key in ("linear", "water"):
                yield key + "-" + suffix, dict(cfg, molecules=samples[key], steps=0)
            neutral = samples["neutral"]
            moved = turned(neutral)
            swapped = [
                dict(v, xyz=[v["xyz"][0], *reversed(v["xyz"][1:])])
                if i in (1, 2, 3)
                else dict(v, xyz=[*v["xyz"][:2], *reversed(v["xyz"][2:])])
                for i, v in enumerate(neutral)
            ]
            for label, items in (
                ("turned", moved),
                ("swapped", swapped),
                ("reordered", neutral[::-1]),
            ):
                yield label + "-" + suffix, dict(cfg, molecules=items, steps=0)


def export_all(root, weights, tag):
    if digest(root / "evidence/protocol.md") != selection.SPEC or not tag.isalnum():
        raise ValueError("Wrong setup")
    torch.set_num_threads(1)
    path = root / "examples" / tag
    path.mkdir()
    grouped = {}
    for key, req in requests():
        cfg, items, elements = selection.decode(req)
        grouped.setdefault((name(cfg), tuple(elements)), []).append((key, req, cfg, items))
    files = {}
    for (_, domain), group in grouped.items():
        info = selection.plan(weights, group[0][2], list(domain))
        loaded = selection.load(weights, info)
        for key, req, cfg, items in group:
            if cfg != info["settings"] or key in files:
                raise ValueError("Wrong mode or repeated case")
            rec = export.render(path / key, req, items, loaded, info)
            files[key] = digest(path / key / "inference.json")
            print(key, rec["graphs"], rec["copies"], rec["retained_r1_parameters"], flush=True)
        del loaded
    if len(files) != 64:
        raise ValueError("Incomplete matrix")
    print(
        save(
            path / "index.json",
            dict(
                spec=selection.SPEC,
                base=selection.R1,
                release=selection.READOUT,
                files=files,
                modules={
                    p.__name__: digest(Path(p.__file__))
                    for p in (selection, frames, export, selection.inference, selection.weights)
                },
                program=digest(Path(__file__)),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("tag")
    export_all(**vars(p.parse_args()))
