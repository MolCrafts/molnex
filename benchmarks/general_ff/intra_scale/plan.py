"""Fixed application set for transfer of one fitted scale from 80. No labels are read here."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from torsion_scan import common as c

SPEC = "c59e2b1bf09f8131cb1e2d8af47ba1eebd5f6b4b144036951c2a542aea316236"
SCORES = "78d4c7232c3f190e25a247f7f08da5eb3d3dca85b02003f12aa2a18d332d6898"
RUN = "3b882bbe58378b39dfdec80ab0504b295abdaacbb1f1d269c539099d5336c188"
OBSERVED = "656ff47e3818d541c85004ad92d9bdd4f616f480e9a5a663c218385508fbc926"
PREVIOUS = "828720bce473720653e3afeafb3bc453870d1f84695800380d8a2b60408c9006"
BASE = 5.0 / 6.0
NEW = ("propane", "isopropanol", "tertbutanol")
AXES = {
    **c.PATHS,
    "propane-CC": (4, 1, 2, 3),
    "isopropanol-CC": (5, 1, 2, 3),
    "isopropanol-CO": (1, 2, 4, 12),
    "tertbutanol-CC": (6, 1, 2, 3),
    "tertbutanol-CO": (1, 2, 5, 15),
}
NAMES = tuple(dict.fromkeys(k.split("-")[0] for k in AXES))
TEST = tuple(AXES) + ("ethanol-map",)
DEV = tuple(c.PATHS)
TRIAL = ("base", "zero", "one")
CANDIDATES = ("base", "half", "fit", "P0")
ALPHA = np.deg2rad(np.arange(7.5, 360, 15))
MAP = np.deg2rad([[a, b] for a in np.arange(7.5, 360, 30) for b in np.arange(7.5, 360, 45)])
FD = np.r_[ALPHA, ALPHA[3] - c.H, ALPHA[3] + c.H]


def load_dev(previous):
    h = c.read(previous / "records/scores.json", SCORES)
    c.require(
        h["native"] == OBSERVED
        and h["design"] == PREVIOUS
        and h["spec"] == c.SPEC
        and c.read(previous / "records/native.json", OBSERVED)["run"] == RUN,
        "Changed 80 fit reference",
    )
    return c.design(previous, PREVIOUS)["systems"], h["profiles"]


def groups(fit):
    return DEV if fit else TEST


def cases(fit):
    names = NAMES[:4] if fit else NAMES
    return [n + "-" + p for n in names for p in (TRIAL if fit else CANDIDATES)]


def angle_array(k):
    return MAP if k == "ethanol-map" else FD[:, None]


def nprimary(k):
    return 96 if k == "ethanol-map" else 24


def axes(k):
    return ("ethanol-CC", "ethanol-CO") if k == "ethanol-map" else (k,)


def test_data(root, token):
    h = c.read(root / "records/design.json", token)
    c.require(
        h["spec"] == SPEC == c.digest(root / "evidence/spec.md")
        and h["plan"] == c.digest(__file__)
        and h["code"] == c.digest(Path(__file__).with_name("geometry.py"))
        and set(h["systems"]) == set(TEST),
        "Wrong scan design",
    )
    for k, info in h["systems"].items():
        x = np.array(info["xyz"])
        c.require(
            x.shape == (len(angle_array(k)), len(info["molecule"]["z"]), 3)
            and len(info["motions"]) == len(axes(k)),
            "Wrong size",
        )
        for u, j, v in zip(axes(k), info["motions"], angle_array(k).T, strict=True):
            c.require(
                tuple(j["path"]) == AXES[u]
                and np.max(abs(c.wrap(c.angle(x, j["path"]) - v))) < 1.0e-10,
                "Wrong rotation",
            )
    return h["systems"]


def project(info, x, f):
    return np.stack([c.project(v, x, f) for v in info.get("motions", [info])], axis=-1)
