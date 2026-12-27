"""Untagged Cartesian field basis shared by the electronic and classical response calculations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import molpy as mp
import numpy as np

SPEC = "1c66b31a8c42a377251f42d44b1f5f546275c90e39d1d3018c7f26ae285c46d4"
LENGTH = 3.0
THOLE = 0.39
BOHR = 0.529177210903
LOW, HIGH = 0.03, 4.0


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, stamp=None):
    if stamp is not None:
        require(digest(path) == stamp, "Changed " + str(path))
    return json.loads(Path(path).read_bytes())


def save(path, value):
    blob = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(blob)
    return digest(path)


def basis():
    e = np.eye(3)

    def tensor(a, b):
        x = np.outer(e[a], e[b])
        return (x + x.T) / np.sqrt(2)

    return np.stack(
        [
            np.diag([1.0, -1.0, 0.0]) / np.sqrt(2.0),
            np.diag([1.0, 1.0, -2.0]) / np.sqrt(6.0),
            tensor(0, 1),
            tensor(0, 2),
            tensor(1, 2),
        ]
    )


def fields(x):
    x = np.asarray(x, float)
    n = len(x)
    require(n > 1 and x.shape == (n, 3) and np.isfinite(x).all(), "Invalid geometry")
    uniform = np.tile(np.eye(3), (n, 1))
    gradient = np.einsum("mij,nj->nim", basis(), mp.op.center_points(x)[0]) / LENGTH
    return np.column_stack((uniform, gradient.reshape(n * 3, 5)))


def roster(root, token):
    require(digest(root / "evidence/spec.md") == SPEC, "Protocol changed")
    r = read(root / "evidence/graphs.json", token)
    require(
        r["spec"] == SPEC
        and len(r["records"]) == 24
        and len(r["maps"]) == 30
        and r["common"] == digest(__file__),
        "Wrong samples",
    )
    return r
