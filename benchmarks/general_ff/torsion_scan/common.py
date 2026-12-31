"""Geometry, sign and provenance shared by the isolated engines and quantum reference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import molpy as mp
import numpy as np

from recorded_sources import sources_for

SPEC = "430c196f5871ce26f5660fd2d6d35082f735d1d2febc4d595e3a7ef96fc40125"
BASE = "9f649ccd1f5c2cb5e011e87c2fcd817e134b6082c500523363bed50f642bb665"
PATHS = {
    "methanol-CO": (3, 1, 2, 6),
    "ethane-CC": (3, 1, 2, 6),
    "dme-CO": (4, 1, 2, 3),
    "ethanol-CC": (4, 1, 2, 3),
    "ethanol-CO": (1, 2, 3, 9),
}
H = 1e-4
ANGLES = np.r_[np.deg2rad(np.arange(0, 360, 15)), np.pi / 4 - H, np.pi / 4 + H]
AUX = (3, 24, 25)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, stamp=None):
    if stamp is not None:
        require(len(stamp) == 64 and digest(path) == stamp, "Mismatch " + str(path))
    return json.loads(Path(path).read_bytes())


def save(path, value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(raw)
    return digest(path)


def design(root, token):
    receipt = root / "records/geometry.json"
    h = read(receipt, token)
    require(
        h["spec"] == SPEC == digest(root / "evidence/spec.md")
        and h["base"] == BASE
        and h["common"] == sources_for(receipt)(__file__)
        and set(h["systems"]) == set(PATHS)
        and h["angles_rad"] == ANGLES.tolist(),
        "Changed torsion design",
    )
    for k, info in h["systems"].items():
        require(
            tuple(info["path"]) == PATHS[k]
            and np.array(info["xyz"]).shape == (26, len(info["molecule"]["z"]), 3),
            "Incorrect geometry",
        )
    return h


def axis(positions, indices):
    a, b, c, d = np.moveaxis(np.asarray(positions)[..., np.asarray(indices) - 1, :], -2, 0)
    unit, _ = mp.op.normalize_vectors(np.asarray(c - b, dtype=float))
    return a, b, c, d, unit


def angle(positions, indices):
    paths = [np.asarray(indices) - 1]
    return mp.Box(mp.core.Cell.undefined()).dihedral_angles(
        np.asarray(positions, dtype=float), paths
    )[..., 0]


def project(info, xyz, forces):
    xyz = np.asarray(xyz, dtype=float)
    f = np.asarray(forces, dtype=float)
    require(
        xyz.shape == f.shape and np.isfinite(xyz).all() and np.isfinite(f).all(),
        "Invalid energy gradient",
    )
    _, b, _, _, u = axis(xyz, info["path"])
    moving = np.asarray(info["moving"])
    lever = xyz[..., moving, :] - b[..., None, :]
    _, torque = mp.op.force_resultants(lever, f[..., moving, :])
    return (torque * u).sum(-1)


def diff(energy, torque):
    return float(abs((energy[25] - energy[24]) / (2 * H) + torque[3]))


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))
