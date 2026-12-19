"""Small response readout for one explicit, mapped graph. Used only when exporting a table."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import molpy as mp
import numpy as np

R1 = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
SPEC = "236b3eefef686a56b58c190eabc1e1e898f4fc41e1c68687a0390c59b2a2e1fe"
SITES = (1, 6, 7, 8, 16, 17)
SHAPE = {
    "bias": (6,),
    "net.0.weight": (64, 512),
    "net.0.bias": (64,),
    "net.2.weight": (1, 64),
    "net.2.bias": (1,),
}
N = sum(int(np.prod(s)) for s in SHAPE.values())
THOLE = 0.39
LOW, HIGH = 0.03, 4.0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(path, stamp):
    require(digest(path) == stamp, "Unrecognized response release")
    m = json.loads(path.read_bytes())
    require(
        m["protocol"] == SPEC
        and m["schema"] == "molnex.r1-site-response.v1"
        and m["parent"] == R1
        and m["step"] == 1408
        and m["arm"] == "r1_context"
        and m["sites"] == list(SITES)
        and m["bounds"] == [LOW, HIGH]
        and m["thole"] == THOLE
        and m["parameters"] == N
        and m["code"] == digest(__file__),
        "Incompatible static response table",
    )
    return m


def validate(w):
    require(
        set(w) == set(SHAPE)
        and all(
            w[k].shape == s and w[k].dtype == np.float64 and np.isfinite(w[k]).all()
            for k, s in SHAPE.items()
        ),
        "Invalid response weights",
    )


def load(path, expected):
    require(digest(path) == expected, "Response weights changed")
    with np.load(path, allow_pickle=False) as f:
        w = {k: f[k] for k in f.files}
    validate(w)
    return w


def sigmoid(x):
    return 1 / (1 + np.exp(np.clip(-x, -700.0, 700.0)))


def predict(z, equivalent, hidden, w):
    """Permutation-equivariant site parameters from R1 backbone values, without coordinates."""
    n = len(z)
    g, h = np.asarray(equivalent), np.asarray(hidden)
    require(
        n > 0
        and all(type(k) is int and k in SITES for k in z)
        and h.shape == (n, 512)
        and h.dtype == np.float64
        and np.isfinite(h).all()
        and g.shape == (n,)
        and np.issubdtype(g.dtype, np.integer),
        "Expected explicit supported R1 sites and equivalence classes",
    )
    e = np.array([SITES.index(k) for k in z])
    groups = mp.core.AtomPartition(g)
    ids = groups.indices
    require(
        np.array_equal(e, e[groups.first_rows][ids]), "Equivalent sites have different elements"
    )
    x = h @ w["net.0.weight"].T + w["net.0.bias"]
    value = (x * sigmoid(x)) @ w["net.2.weight"].T + w["net.2.bias"]
    logits = w["bias"][e] + 0.25 * value[:, 0]
    means = groups.means(logits)
    result = LOW + (HIGH - LOW) * sigmoid(means[ids])
    require(
        np.isfinite(means).all() and (LOW < result).all() and (result < HIGH).all(),
        "Unphysical polarizability",
    )
    return result
