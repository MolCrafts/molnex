"""Synthetic templates for native validation, with fixed element and graph identities."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from field_response import common as c
from permanent_export import examples, infer, tables, topology
from three_axis import export, forecast, labels, moments

TRIMETHYL = "[N:1]([C:2]([H:5])([H:6])[H:7])([C:3]([H:8])([H:9])[H:10])[C:4]([H:11])([H:12])[H:13]"
TEMPLATES = {
    **{k: forecast.smiles(*d[:2]) for k, d in forecast.MOLECULES.items()},
    "NMe3": TRIMETHYL,
    "H2O": examples.WATER,
    "MeNH2": examples.METHYLAMINE,
    "BH3": forecast.smiles("B", "H"),
}
SUITE = [(k, "H2O") for k in (*forecast.MOLECULES, "NMe3")] + [("NH3", "NF3"), ("PH3", "MeNH2")]


def request(rank, names, nh2=False):
    return dict(
        templates={k: TEMPLATES[k] for k in names},
        permanent_rank=rank,
        nh2=nh2,
        polarization=False,
        penetration=False,
        short_range="off",
    )


def trimethyl(x):
    coords = list(x)
    for p in x[1:]:
        axis = mp.op.normalize(p)
        a = mp.op.normalize(mp.op.cross_products(axis, np.array([0.0, 0.0, 1.0])))
        b = mp.op.cross_products(axis, a)
        for t in np.deg2rad([30, 150, 270]):
            u, v, _ = mp.op.axis_angle([0.0, 0.0, 1.0], t)[:, 0]
            coords.append(p + 1.09 * (axis / 3.0 + np.sqrt(8.0 / 9.0) * (u * a + v * b)))
    return np.stack(coords)


def xyz(k, h, angles=(0.0, 120.0, 240.0)):
    if k == "MeNH2":
        return np.asarray([r[2:] for r in examples.N])
    if k == "H2O":
        return mp.op.transform_points(
            np.asarray([r[2:] for r in examples.W], float), np.eye(3), [0, 0, -3.25]
        )
    if k == "NMe3":
        return trimethyl(forecast.shape(1.46, h, angles))
    size = 1.19 if k == "BH3" else forecast.MOLECULES[k][2]
    return forecast.shape(size, h, angles)


def pair(names, h, asymmetric=False):
    left, right = names
    a = xyz(left, h, (0.0, 113.0, 244.0) if asymmetric else (0.0, 120.0, 240.0))
    if asymmetric:
        a[1] += [0.018, 0.011, -0.013]
        a[3] += [0.023, -0.025, 0.033]
    b = mp.op.transform_points(
        xyz(right, -0.17 if asymmetric else -0.25), np.eye(3), [0.36, -0.21, 4.03]
    )
    return a, b


def geometry(top, names, positions):
    items = []
    for k, x in zip(names, positions, strict=True):
        zs = top.templates[top.refs[k]].graph["z"].tolist()
        items.append(
            dict(
                template=k,
                atoms=[[i + 1, z, *r.tolist()] for i, (z, r) in enumerate(zip(zs, x, strict=True))],
            )
        )
    return dict(steps=0, instances=items)


def run(a):
    torch.set_num_threads(1)
    seal = c.read(a.root / "records/lock.json", labels.LOCK)
    originals = c.read(a.root / "evidence/predictions.json", seal["predictions"])["graphs"]
    output = {}
    source = infer.Source(a.kit / "weights", a.extra / "weights")
    a.dest.mkdir()
    for rank in (0, 1, 2):
        t = topology.decode(request(rank, TEMPLATES, rank > 0))
        net, extra = infer.restore(t, source, infer.plan(t, source))
        data = infer.predict(t, net, extra)
        dest = a.dest / f"rank{rank}"
        token = tables.write(dest, t, data)
        for name, k in t.refs.items():
            row = data["tables"][k]
            if name in originals:
                np.testing.assert_allclose(row["q"], originals[name]["q"], atol=1e-12, rtol=0)
                if rank:
                    np.testing.assert_allclose(
                        row["coeff"],
                        np.asarray(originals[name]["coeff"])[:, : len(row["coeff"][0])],
                        atol=1e-12,
                        rtol=0,
                    )
            if rank:
                expected = [0] if name in (*originals, "NMe3") else []
                c.require(moments.members(row) == expected, (name, row["recipe"]))
        for names in SUITE:
            for h, skew in ((0.0, False), (0.2, True), (0.4, False), (1 / 3, False), (-0.4, False)):
                coords = pair(names, h, skew)
                export.bind(t, geometry(t, names, coords))
        output[str(rank)] = token
        print(rank, token)
    print(
        c.save(
            a.dest / "record.json",
            dict(
                program=c.digest(__file__),
                tables=output,
                source=labels.LOCK,
                export=c.digest(export.__file__),
                moment=c.digest(moments.__file__),
                suite=SUITE,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "kit", "extra", "dest"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
