"""Freeze one graph readout per symmetric molecule before the umbrella scan."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import reference as ref
from field_response import common as c
from permanent_export import coordinates, infer, topology
from pyramidal import rigid
from three_axis import moments
from transfer import challenge_qm

MOLECULES = {
    "NH3": ("N", "H", 1.01),
    "PH3": ("P", "H", 1.42),
    "NF3": ("N", "F", 1.37),
    "PF3": ("P", "F", 1.56),
}
LEVELS = (0.0, 0.00001, 0.001, 0.025, 0.1, 0.2, 0.4)
HEIGHTS = tuple(sorted({sign * h for h in LEVELS for sign in (1.0, -1.0)}))
RADII = (1.6, 2.0)


def smiles(center, outer):
    return f"[{center}:1]([{outer}:2])([{outer}:3])[{outer}:4]"


def ligands(lengths, heights, azimuths):
    """Place three bonds with signed direction cosines along z and azimuths in radians."""
    lengths, heights, azimuths = (np.asarray(v, dtype=float) for v in (lengths, heights, azimuths))
    c.require(
        lengths.shape == heights.shape == azimuths.shape == (3,)
        and np.isfinite([lengths, heights, azimuths]).all()
        and np.all(lengths > 0)
        and np.all(abs(heights) <= 1),
        "Invalid three-ligand geometry",
    )
    xyz = np.zeros((4, 3))
    for i, (length, h, theta) in enumerate(zip(lengths, heights, azimuths, strict=True), 1):
        radial = np.array([[np.sqrt(1 - h * h), 0.0, 0.0]])
        rotation = mp.op.axis_angle([0.0, 0.0, 1.0], theta)
        xyz[i] = length * mp.op.transform_points(radial, rotation, [0.0, 0.0, h])[0]
    return xyz


def shape(length, h, angles=(0.0, 120.0, 240.0)):
    return ligands([length] * 3, [h] * 3, np.radians(angles))


def parameters(root):
    request = dict(
        templates={k: smiles(*props[:2]) for k, props in MOLECULES.items()},
        permanent_rank=2,
        nh2=False,
        polarization=False,
        penetration=False,
        short_range="off",
    )
    top = topology.decode(request)
    source = infer.Source(root, root)
    model, extra = infer.restore(top, source, infer.plan(top, source))
    table = infer.predict(top, model, extra)
    rows = {k: table["tables"][v] for k, v in top.refs.items()}
    c.require(
        all(moments.members(r) == [0] for r in rows.values())
        and table["graph_evaluations"] == 4
        and table["batches"] == 1,
        "Not a THREE axis",
    )
    return rows


def esp(points, x, q, mu, theta):
    grid = mp.ff.charge.EspGrid(points, x, coulomb=ref.COULOMB)
    moments = mp.ff.charge.AtomicMultipoles(mu, theta)
    return grid.density_potential(np.asarray(q, float), None, moments)


def calculate(row, x):
    m, q = rigid.lab(row, torch.from_numpy(x))
    u, t = moments.lab(row, torch.from_numpy(x))
    return [(m.numpy(), q.numpy()), (u.numpy(), t.numpy())]


def assemble(label, data, grids):
    length = MOLECULES[label][2]
    q = np.asarray(data["q"])
    for i, h in enumerate(HEIGHTS):
        x = shape(length, h)
        c.require(not coordinates.inspect(data["z"], data["bonds"], x), "Geometry mismatch")
        pairs = calculate(data, x)
        dipoles = mp.ff.charge.molecular_dipoles(x, q, np.stack([a for a, _ in pairs]))
        if abs(h) >= 1.0 / 3:
            for old, new in zip(*pairs, strict=True):
                np.testing.assert_allclose(old, new, rtol=0, atol=1.0e-12)
        uid = f"{label}_{i:02d}"
        potentials = {}
        for radius in RADII:
            points = ref.points(data["z"], x, (radius,), count=40, phase=0.521)
            grids[f"{uid}_base_{radius}"] = points
            potentials[str(radius)] = [esp(points, x, q, m, t).tolist() for m, t in pairs]
        yield dict(
            uid=uid,
            h=float(h),
            band=label,
            net=0,
            x=x.tolist(),
            z=data["z"],
            reference=dict(q=data["q"], mu=pairs[0][0].tolist()),
            dipoles=np.array(dipoles).tolist(),
            potentials=potentials,
            center=[dict(mu=m[0].tolist(), theta=t[0].tolist()) for m, t in pairs],
        )


def run(a):
    torch.set_num_threads(1)
    c.require(c.digest(a.root / "evidence/spec.md") == moments.SPEC, "Wrong protocol")
    graphs = parameters(a.weights)
    grids = {}
    records = [p for label, row in graphs.items() for p in assemble(label, row, grids)]
    c.require(len(records) == 52 and len(grids) == 104, "Missing inversion pairs")
    points = a.root / "evidence/points.npz"
    with points.open("xb") as f:
        np.savez(f, **grids)
    panel = c.save(a.root / "evidence/predictions.json", dict(graphs=graphs, records=records))
    for k in graphs:
        d = np.asarray([v["dipoles"] for v in records if v["band"] == k]) * ref.DEBYE
        print(k, len(d), "two-sided dipole at +/-1e-5", d[7, :, 2] - d[5, :, 2])
    print(
        c.save(
            a.root / "records/lock.json",
            dict(
                program=c.digest(__file__),
                axis=c.digest(moments.__file__),
                spec=moments.SPEC,
                model=topology.R1,
                calculator=c.digest(challenge_qm.__file__),
                predictions=panel,
                points=c.digest(points),
                radii=RADII,
                cases=len(records),
                method="RKS PBE0",
                basis=challenge_qm.BASIS["default"],
                grid=4,
                production=False,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
