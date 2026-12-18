"""Idealized coordinates for periodic tests. No force-field labels or experimental fits."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

from nonbonded.identity import save

WATER = "[O:1]([H:2])[H:3]"
ANGLE = np.deg2rad(104.52)
XW = 0.9572 * np.array([[0, 0, 0], [1, 0, 0], mp.op.axis_angle([0, 0, 1], ANGLE)[:, 0]])


def request(groups, box=32.0, solver="ewald", steps=512, save_every=32):
    return dict(
        mode="static",
        box_A=box,
        solver=solver,
        steps=steps,
        save_every=save_every,
        templates=groups,
    )


def group(name, smiles, x, origin):
    points = np.asarray(x, dtype=float)
    return dict(
        name=name,
        smiles=smiles,
        copies=[mp.op.transform_points(points, np.eye(3), p).tolist() for p in origin],
    )


def mixture():
    ch3 = np.array(
        [
            [0, 0, 0],
            [1.42, 0, 0],
            [1.74, 0.906, 0],
            [-0.36, 1.03, 0],
            [-0.36, -0.515, 0.892],
            [-0.36, -0.515, -0.892],
        ]
    )
    ammonium = (
        np.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * 1.03 / np.sqrt(3)
    )
    formate = np.array([[-0.59, 1.1, 0], [0, 0, 0], [-0.59, -1.1, 0], [1.1, 0, 0]])
    return request(
        [
            group(
                "water",
                WATER,
                XW,
                [[-0.2, 9, 9], [2.62, 9.1, 9], [29.0, 8.8, 9.1], [8.2, 15.1, 9.9]],
            ),
            group(
                "methanol",
                "[C:1]([O:2][H:3])([H:4])([H:5])[H:6]",
                ch3,
                [[14.4, 9.8, 9.6], [15.5, 13.8, 8.9]],
            ),
            group("ammonium", "[N+:1]([H:2])([H:3])([H:4])[H:5]", ammonium, [[5.2, 11.5, 10]]),
            group("formate", "[O-:1][C:2](=[O:3])[H:4]", formate, [[8.9, 11.6, 10.2]]),
        ]
    )


def shifted(req):
    groups = []
    for g in reversed(req["templates"]):
        copies = [
            mp.op.transform_points(
                np.asarray(x, dtype=float), np.eye(3), [5.75, -9.0, 22.125]
            ).tolist()
            for x in reversed(g["copies"])
        ]
        groups.append(dict(g, copies=copies))
    return dict(req, templates=groups, steps=0, save_every=1)


def bulk(n=9):

    dx = 3.104
    pos = dx * (np.indices((n,) * 3).reshape(3, -1).T + 0.5)
    rng = np.random.default_rng(20261213)
    quaternions = rng.standard_normal((len(pos), 4))[:, [3, 0, 1, 2]]
    xyz = [
        mp.op.transform_points(XW, mp.op.quat_to_matrix(q).T, p).tolist()
        for q, p in zip(quaternions, pos, strict=True)
    ]
    return request(
        [dict(name="water", smiles=WATER, copies=xyz)],
        box=n * dx,
        solver="pppm",
        steps=1024,
        save_every=128,
    )


def ethanol():
    x = [
        [0, 0, 0],
        [1.52, 0, 0],
        [1.99, 1.33, 0],
        [-0.36, -1.03, 0],
        [-0.36, 0.515, 0.892],
        [-0.36, 0.515, -0.892],
        [1.88, -0.515, 0.892],
        [1.88, -0.515, -0.892],
        [2.95, 1.23, 0],
    ]
    s = "[C:1]([C:2]([O:3][H:9])([H:7])[H:8])([H:4])([H:5])[H:6]"
    return dict(
        request(
            [
                group("ethanol", s, x, [[27.95, 8.75, 12.44], [6.0, 10.0, 9.0]]),
                group(
                    "water",
                    WATER,
                    XW,
                    [[0.77, 10.18, 12.56], [10.72, 11.66, 9.14], [2.0, 15.1, 11.5]],
                ),
            ],
            save_every=1,
        ),
        method="molecular",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    d = p.parse_args().dest
    mix = mixture()
    cases = dict(
        mix=mix,
        shifted=shifted(mix),
        mesh=dict(mix, solver="pppm", steps=0),
        water=bulk(),
        binary=dict(mix, templates=mix["templates"][:2], steps=32),
        pair=dict(
            mode="static",
            steps=512,
            molecules=[
                dict(smiles=WATER, xyz=mp.op.transform_points(XW, np.eye(3), p).tolist())
                for p in ([0, 0, 0], [2.9, 0.1, 0])
            ],
        ),
    )
    cases["polar"] = dict(cases["pair"], mode="mutual")
    for k, v in cases.items():
        print(k, save(d / (k + ".json"), v))


if __name__ == "__main__":
    main()
