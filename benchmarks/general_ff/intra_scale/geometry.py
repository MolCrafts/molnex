"""Construct offline rotations of five known and five new axes and a coupled ethanol surface."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from intra_scale import plan
from native_torsion import fixtures, topology
from nonbonded.identity import parse
from torsion_scan import common as c

TEMPLATES = {
    **fixtures.ORGANIC,
    "propane": ("CCC", ("c3", "c3", "c3", *["hc"] * 8)),
    "isopropanol": (
        "CC(C)O",
        ("c3", "c3", "c3", "oh", "hc", "hc", "hc", "h1", "hc", "hc", "hc", "ho"),
    ),
    "tertbutanol": ("CC(C)(C)O", ("c3", "c3", "c3", "c3", "oh", *["hc"] * 9, "ho")),
}


def make(name):
    raw, types = TEMPLATES[name]
    m = mp.perceive.add_hydrogens(chemistry.read_graph(raw))
    chemistry.relax(m, 1137, max_steps=1000)
    mp.core.AtomMap.identity(m.n_atoms).assign(m)
    s = mp.io.smiles.write_smiles(
        m, canonical=False, hydrogens="organic_subset", include_stereo=True
    )
    x = m.coords
    x, _ = mp.op.center_points(x)
    row = parse(s)
    c.require(row["net"] == 0 and row["z"] == [v["atomic_number"] for v in m.atoms], "Atom map")
    terms = fixtures.stars.valence(m, types, topology.paths(s, x[None], 2))
    return m, row, terms, x


def geometry(k, state):
    m, row, harmonic, x = state
    distance = chemistry.distance_matrix(m)
    motion = []
    for axis in plan.axes(k):
        path = plan.AXES[axis]
        a, b, d, e = np.array(path) - 1
        move = np.flatnonzero(distance[d] < distance[b])
        c.require(
            a not in move
            and b not in move
            and d in move
            and e in move
            and distance[a, e] == 3
            and distance[a, b] == distance[b, d] == distance[d, e] == 1,
            "Path mismatched",
        )
        motion.append(dict(path=path, moving=move.tolist()))
    result = []
    for values in plan.angle_array(k):
        m.coords = x
        for info, theta in zip(motion, values, strict=True):
            mp.conformer.set_dihedral(m, [i - 1 for i in info["path"]], float(theta))
        coords = m.coords
        for info, theta in zip(motion, values, strict=True):
            c.require(
                abs(c.wrap(c.angle(coords, info["path"]) - theta)) < 1.0e-12, "Rotation degree"
            )
        result.append(coords)
    free = mp.Box(mp.core.Cell.undefined())
    i, j = np.triu_indices(len(x), 1)
    pairs = np.stack([free.distances(y[i], y[j]) for y in result])
    pathlen = distance[i, j]
    fixed = pathlen <= 2
    c.require(
        np.max(abs(pairs[:, fixed] - free.distances(x[i], x[j])[fixed])) < 1.0e-10,
        "Geometry changed",
    )
    low = float(pairs[:, ~fixed].min())
    c.require(low > 0.7 and pairs.max() < 6, "Changed distance range")
    return dict(
        molecule=row,
        initial=x.tolist(),
        motions=motion,
        xyz=np.array(result).tolist(),
        harmonic=harmonic,
        min_nonbonded_A=low,
    )


def prepare(a):
    known, _ = plan.load_dev(a.previous)
    c.require(c.digest(a.root / "evidence/spec.md") == plan.SPEC, "Wrong protocol")
    host = fixtures.host(a.host)
    catalog = {}
    systems = {}
    for key in plan.TEST:
        name = key.split("-")[0]
        if name not in catalog:
            catalog[name] = make(name)
        info = geometry(key, catalog[name])
        if key in known:
            for k in ("molecule", "harmonic"):
                c.require(info[k] == known[key][k], "Changed shared template")
            c.require(info["motions"][0]["moving"] == known[key]["moving"], "Different atoms")
        if key != "ethanol-map":
            print(
                key,
                len(info["xyz"]),
                info["motions"][0]["path"],
                info["min_nonbonded_A"],
                flush=True,
            )
        systems[key] = info
    token = c.save(
        a.root / "records/design.json",
        dict(
            spec=plan.SPEC,
            source=plan.SCORES,
            code=c.digest(__file__),
            plan=c.digest(plan.__file__),
            host=host,
            systems=systems,
        ),
    )
    plan.test_data(a.root, token)
    print(token)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "previous", "host"):
        p.add_argument(key, type=Path)
    prepare(p.parse_args())
