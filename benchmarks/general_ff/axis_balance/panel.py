"""Rigid- and permutation-unique geometries, disjoint by configuration and by species."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import reference as ref
from field_response.common import digest, read, require, save
from permanent_export import infer, topology
from three_axis import forecast, labels, moments
from transfer import challenge_qm as qm

SPEC = "662c4e4b44d10ba5a9093657088a41c4cf6bd516c8a180eca29f90c13aab7d20"
SPECIES = {
    **forecast.MOLECULES,
    "NCl3": ("N", "Cl", 1.76),
    "PBr3": ("P", "Br", 2.22),
    "PCl3": ("P", "Cl", 2.04),
    "NBr3": ("N", "Br", 1.91),
}
NOVEL = ("PCl3", "NBr3")
HEIGHTS = {
    "fit": (0.013, -0.075, 0.133, -0.185, 0.241, -0.295, 0.354, -0.402, 0.455),
    "dev": (-0.046, 0.164, -0.311, 0.425),
    "held": (0.007, -0.111, 0.215, -0.266, 0.378, -0.469),
}


def predict(weights):
    top = topology.decode(
        dict(
            templates={k: forecast.smiles(*v[:2]) for k, v in SPECIES.items()},
            permanent_rank=2,
            nh2=False,
            polarization=False,
            penetration=False,
            short_range="off",
        )
    )
    src = infer.Source(weights, weights)
    net, extra = infer.restore(top, src, infer.plan(top, src))
    data = infer.predict(top, net, extra)
    tables = {k: data["tables"][v] for k, v in top.refs.items()}
    require(all(moments.members(v) == [0] for v in tables.values()), "Invalid axial recipes")
    return tables


def signature(x):
    i, j = np.triu_indices(4, 1)
    return tuple(np.round(np.sort(mp.Box(mp.core.Cell.undefined()).distances(x[i], x[j])), 6))


def group(name, split):
    z = SPECIES[name][2]
    rng = np.random.default_rng([142, list(SPECIES).index(name), list(HEIGHTS).index(split)])
    for distorted in (False, True):
        for j, h in enumerate(HEIGHTS[split]):
            if distorted:
                azimuth = np.deg2rad([0, 120, 240]) + rng.uniform(-0.15, 0.15, 3)
                heights = -h + rng.uniform(-0.075, 0.075, 3)
                bonds = z * (1 + rng.uniform(-0.06, 0.06, 3))
                x = forecast.ligands(bonds, heights, azimuth)
            else:
                x = forecast.shape(z * (1 + rng.uniform(-0.043, 0.043)), h)
            yield dict(
                uid=f"{name}_{split}_{int(distorted)}_{j}",
                band=name,
                split=split,
                distorted=distorted,
                x=x.tolist(),
                net=0,
            )


def shell(row, scale):
    return ref.points(row["z"], np.asarray(row["x"]), (scale,), count=48, phase=0.314159)


def prepare(root, history, weights):
    require(digest(root / "evidence/spec.md") == SPEC, "Unexpected plan")
    torch.set_num_threads(1)
    originals = read(
        history / "evidence/predictions.json",
        read(history / "records/lock.json", labels.LOCK)["predictions"],
    )
    table = predict(weights)
    samples = []
    for name, r in table.items():
        if name in originals["graphs"]:
            for key in ("q", "coeff", "recipe"):
                np.testing.assert_allclose(
                    r[key], originals["graphs"][name][key], atol=1e-12, rtol=0
                )
        seen = {signature(np.array(v["x"])) for v in originals["records"] if v["band"] == name}
        for split in ("held",) if name in NOVEL else tuple(HEIGHTS):
            for v in group(name, split):
                x = np.array(v["x"])
                sig = signature(x)
                require(sig not in seen, "Duplicate reference")
                seen.add(sig)
                v.update(z=r["z"])
                mu, _ = moments.lab(r, torch.from_numpy(x))
                v["reference"] = dict(q=r["q"], mu=mu.tolist())
                v["points"] = {str(s): len(shell(v, s)) for s in forecast.RADII}
                samples.append(v)
    require(len(samples) == 252 and len({v["uid"] for v in samples}) == 252, "Invalid panel")
    print(
        save(
            root / "records/panel.json",
            dict(
                spec=SPEC,
                panel=digest(__file__),
                native_axis=digest(moments.__file__),
                source=topology.R1,
                calculator=digest(qm.__file__),
                reference=digest(ref.__file__),
                graphs=table,
                rows=samples,
                radii=forecast.RADII,
                novel=NOVEL,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "history", "weights"):
        p.add_argument(key, type=Path)
    prepare(**vars(p.parse_args()))
