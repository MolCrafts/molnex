"""Fixed water template and normalized independent source placements."""

from __future__ import annotations

from pathlib import Path

import molpy as mp
import numpy as np

from field_response import common as c
from field_response.common import require

SPEC = "4b26cc89862bc62a6c802fa800afa942f53f7cd126de167de46cd59b118b42d0"
GEOMETRY = "07fb30c4627595be85f5208a33b45accf56394caa1e29e9ff986b5dcca05eea3"
TABLE = "1480e0ea0882abc897428172a8da0394cbd450ecd1027622d611a6a8d95d88b8"
PARENT = "52310e4e8b0ca34737e125497d24e92c717d1f2290904f36e7d2dafc2f189b38"
AXES = "555f8a83dc231a0d663ae306bc46210277a51a77a9c9ea1fb42d55030a994070"
FRAMES = "a06e06e6bca1a3b46f594280b478800163482c02dd771cf751256b644915d5b2"
EXTERNAL = "07f0cc6627ef26713c05b073390d520c03712aecedddd73a8879ebda4a7df53c"
PROGRAM = "7b96d040f77aabf3c7877bbf64ca16f5995d2f3096cc84bcc9b60ad6fcc38acf"
QM = "a2cd9eda4c8f63b54ea9c96638c2daf3f218c3d2a6b72d7a1b3d6f4fc7c1e5cf"
SEED = 137
DISTANCES = (2.85, 3.65, 5.5)
ARMS = ("base", "moment", "uniform", "local", "joint")
LIMITS = np.array([[0.10, 0.03, 0.08], [2.50, 1.0, 0.65]])


def water(root, parent):
    require(c.digest(root / "evidence/spec.md") == SPEC, "Changed 91 protocol")
    old = c.read(parent / "inputs/index.json", PARENT)
    folder = parent / "inputs/P"
    source = c.read(folder / "inference.json", old["records"]["P"]["inference"])
    case = c.read(folder / "deck.json", source["deck"])
    obj = c.read(folder / "request.json", GEOMETRY)
    p = c.read(folder / "parameters.json", TABLE)
    t = p["templates"]["water"]
    require(
        source["request"] == GEOMETRY
        and case["parameters"] == TABLE
        and source["graphs"] == 1
        and source["copies"] == 729
        and not source["graph_calls_per_step"]
        and p["permanent_rank"] == 2
        and p["polarization"]
        and t["z"] == [8, 1, 1]
        and t["net"] == 0
        and t["q"][1] == t["q"][2]
        and t["thole"] == 0.39
        and t["alpha"][1] == t["alpha"][2]
        and t["coeff"][1] == t["coeff"][2],
        "Changed B8 water template",
    )
    first = np.asarray(obj["templates"][0]["copies"][0])
    x = mp.op.transform_points(first, np.eye(3), -first[0])
    (a, b), _ = mp.op.normalize_vectors(x[1:])
    # The bisector is z and the in-plane difference is x.
    axes = mp.op.orthonormal_frame(a + b, a - b)
    xyz = mp.op.transform_points(x, axes[:, [1, 2, 0]].T, np.zeros(3))
    np.testing.assert_allclose(xyz[:, 1], 0.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(xyz[1], xyz[2] * [-1, 1, 1], atol=1e-11, rtol=0)
    return xyz, {
        k: t[k]
        for k in ("z", "q", "bonds", "net", "recipe", "coeff", "smiles", "alpha", "thole")
    }


def placements(x):
    require(
        x.shape == (3, 3) and np.isfinite(x).all() and mp.op.vector_lengths(x[0]) < 1e-12,
        "Put the oxygen at the origin",
    )
    rng = np.random.Generator(np.random.PCG64(SEED))
    for radius in DISTANCES:
        n = 0
        out = []
        while len(out) < 8:
            n += 1
            require(n < 10000, "Insufficient admissible orientations")
            direction = rng.standard_normal(3)
            q = rng.standard_normal(4)
            rotation = mp.op.quat_to_matrix(q[[3, 0, 1, 2]])
            position = mp.op.transform_points(x, rotation, radius * mp.op.normalize(direction))
            if mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, position).min() >= 1.45:
                out.append(position)
        yield radius, np.asarray(out), n


def native_stamp(code=c.digest):
    root = Path(__file__).resolve().parents[1]
    return dict(
        plan=SPEC,
        geometry=GEOMETRY,
        table=TABLE,
        input=PARENT,
        axes=code(root / "axes.py"),
        frames=code(root / "native_rank/frames.py"),
        seed=SEED,
        distances=list(DISTANCES),
        code=code(__file__),
    )
