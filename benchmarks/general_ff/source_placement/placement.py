"""Water source assignment controls at fixed molecular monopole through quadrupole."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from fixed_fit.contract import require
from liquid_check import system as water
from local_readout import physics
from native_rank import export, frames
from native_tables import frames as molecular
from nonbonded.identity import read

SPEC = "9bfd6b28eb87586add6bfb50de766c5d5ea76fe3a094e8c2657a2b95cb8f2e76"
DATA = "64bbff79b37144ef7fc87a23196007a26b3292bae6a597f0dff4933d732278a9"
TABLE = "aa1c474972a725e092c306ff4c9a8c523f536e34fdb7eecd08eab455555e01ca"
LABELS = ("B", "Q", "O", "H")


def pack(t, x):
    d, q = physics.moments(t, x)
    return np.r_[d, q.ravel()]


def displaced(base, delta, arm):
    require(arm in LABELS[1:], "Unknown assignment")
    out = deepcopy(base)
    a, b, c = delta
    if arm == "Q":
        out["q"] = (np.asarray(base["q"]) + np.array([-2, 1, 1]) * a).tolist()
    else:
        for j in (0,) if arm == "O" else (1, 2):
            out["coeff"][j][1] += float(a)
    out["coeff"][0][2] += float(b)
    out["coeff"][0][3] += float(c)
    return out


def assign(base, x, target):
    require(
        base["z"] == [8, 1, 1]
        and base["q"][1] == base["q"][2]
        and base["coeff"][1] == base["coeff"][2]
        and abs(sum(base["q"])) < 1e-12
        and base["net"] == 0,
        "Invalid rigid template",
    )
    out = {"B": base}
    meta = {}
    original = pack(base, x)
    goal = pack(target, x)
    rotation, _ = np.linalg.qr(np.random.default_rng(105137).normal(size=(3, 3)))
    for arm in LABELS[1:]:
        design = np.stack([pack(displaced(base, y, arm), x) - original for y in np.eye(3)], 1)
        delta, _, rank, sv = np.linalg.lstsq(design, goal - original, rcond=None)
        require(rank == 3 and sv[-1] > 1e-6, "Unidentifiable control")
        t = displaced(base, delta, arm)
        require(
            abs(sum(t["q"])) < 1e-12 and t["coeff"][1] == t["coeff"][2],
            "Broken neutrality or equivalence",
        )
        if arm != "Q":
            require(t["q"] == base["q"], "Changed monopoles")
        else:
            for key in ("q", "coeff"):
                np.testing.assert_allclose(t[key], target[key], atol=1e-12, rtol=0)
            t = target
        np.testing.assert_allclose(pack(t, x), goal, atol=1e-12, rtol=0)
        mu, theta = physics.moments(t, x[[0, 2, 1]] @ rotation + [1.0, 3.2, -1.25])
        np.testing.assert_allclose(mu, goal[:3] @ rotation, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            theta, rotation.T @ goal[3:].reshape(3, 3) @ rotation, atol=1e-12, rtol=0
        )
        out[arm] = t
        meta[arm] = dict(
            delta=delta.tolist(), singular=sv.tolist(), moments=pack(t, x).tolist()
        )
    return out, meta


def templates(root):
    rows = read(root / "records/readout.json", TABLE)
    data = read(root / "records/supervision.json", DATA)
    x = np.asarray(data["origin"])
    b, q = [rows["arms"][k]["template"] for k in ("base", "moment")]
    t, meta = assign(b, x, q)
    for v in t.values():
        require(v["alpha"] == b["alpha"] and v["thole"] == b["thole"], "Changed polarization")
        v["frames"] = frames.project(v, x)
    return t, meta


def render(t, field):
    require(field in ("M", "S"), "Unsupported polarization")
    row = t.copy()
    if field == "S":
        del row["alpha"], row["thole"]
    return export.parameters({"water": row})


def verify(original, new):
    a, b = original.splitlines(), new.splitlines()
    require(len(a) == len(b), "Different parameter layout")
    numeric = set()
    for j, line in enumerate(a):
        if line.startswith("multipole "):
            numeric.update(range(j, j + 5))
    require(len(numeric) == 15, "Unexpected source")
    for i, (v, w) in enumerate(zip(a, b, strict=True)):
        if i in numeric:
            p, q = v.split(), w.split()
            k = 4 if v.startswith("multipole ") else 0
            require(p[:k] == q[:k], "Changed axes")
            np.testing.assert_allclose(
                np.asarray(p[k:], float), np.asarray(q[k:], float), atol=1e-12, rtol=0
            )
        else:
            require(v == w, "Changed parameter " + v)


def replace(text, old, new):
    if old == new:
        return text
    return molecular.water_charges(text, old, new, water.N, amoeba=True)
