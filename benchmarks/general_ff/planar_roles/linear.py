"""A graph-only odd readout with a separate, once-per-copy assignment."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from field_response import common as c
from planar_roles import encode, measure, roles, surfaces
from reference import DEBYE

FROZEN = {
    1: "6433df8e0a1e88e876acae44384ff9fbd850e925957dbc015ef2e06cd4b93a22",
    2: "97f0c0ee1fcff2d16007c29d7e1c893b662972db60fb3731ae605caf27126541",
}
GRAM = {
    1: "fe23f708ed318d4658edd472c999d9059bd6ca4520e38e67eeb9e4fe00571c09",
    2: "6824bd8e64a945d556310bdbeff8e710b04a06b117acde521d26b045ed9dba91",
}
TRIAL = "c9809e03678bc6bfac8d41263336da0b47cddd4fe5e737b47d214b2f157d1bfc"
TASKS = ("alkene", "amide")
TARGETS = ("Q", "E")
LIMITS = np.array([0.04, 0.08])
SIZE = encode.WIDTH


def regularize(normal, target):
    """One deterministic, trace-scaled ridge solve, with no intercept."""
    matrix = 0.5 * (normal + normal.T)
    alpha = float(np.trace(matrix) / len(matrix))
    c.require(
        np.isfinite(matrix).all() and np.isfinite(target).all() and alpha > 0, "No eligible sites"
    )
    matrix = matrix + alpha * np.eye(len(matrix))
    w = np.linalg.solve(matrix, target)
    error = float(np.linalg.norm(matrix @ w - target) / max(np.linalg.norm(target), 1e-12))
    c.require(error < 1.0e-10, "Unconverged odd readout")
    return w, dict(alpha=alpha, error=error)


def amplitudes(hidden_difference, weights):
    """Only graph hidden-state differences are arguments to the model."""
    x = np.asarray(hidden_difference)
    c.require(
        x.ndim == 2
        and x.shape[1] == SIZE
        and weights.shape == (SIZE, 2)
        and np.isfinite(x).all()
        and np.isfinite(weights).all(),
        "Unrecognized planar readout",
    )
    return np.clip((x / np.sqrt(SIZE)) @ weights, -LIMITS, LIMITS)


@dataclass
class Datum:
    key: str
    uid: str
    kind: str
    hidden: np.ndarray
    target: np.ndarray
    gram: np.ndarray

    @property
    def dev(self):
        return int(self.key[-8:], 16) % 5 == 0

    @property
    def joint(self):
        return 0.25 * self.gram[0] + self.gram[1]

    def quadratic(self):
        g = self.joint
        return g[1:, 1:], -g[1:, 0]

    def oracle(self):
        a, b = self.quadratic()
        return np.linalg.lstsq(a, b, rcond=1.0e-11)[0]

    def errors(self, delta):
        c.require(delta.shape == self.target.shape, "Wrong number of ligand pairs")
        vec = np.r_[1.0, delta]
        val = np.einsum("i,kij,j->k", vec, self.gram, vec)
        c.require(np.isfinite(val).all() and val.min() > -1.0e-8, "Bad field error")
        return np.sqrt(np.maximum(val, 0.0))


def summarize(row, hidden, start, grams):
    q = np.asarray(row["q"])
    x = np.asarray(row["x"])
    mu = np.asarray(row["mu"])
    n = len(q)
    pairs = np.array(row["install"])
    m = len(pairs)
    c.require(
        start.shape == q.shape == (n,)
        and hidden.shape == (m, SIZE)
        and grams.shape == (2, n + 1, n + 1),
        "Unexpected shapes",
    )
    p = np.zeros((n, m))
    p[pairs[:, 0], np.arange(m)] = 1.0
    p[pairs[:, 1], np.arange(m)] = -1.0
    np.testing.assert_array_equal(start @ p, np.zeros(m))
    np.testing.assert_allclose(q @ p * 0.5, row["contrasts"], rtol=0, atol=1.0e-15)
    # The constant column is the original R1 error. Other columns are
    # opposite point charges at the paired sites of the same molecule.
    base = np.zeros((n + 1, m + 1))
    base[:-1, 0] = start
    base[-1, 0] = 1.0
    base[:n, 1:] = p
    field = base.T @ grams @ base
    dip = DEBYE * np.column_stack([(start - q) @ x - mu.sum(axis=0), x.T @ p])
    joint = np.stack([field[0], dip.T @ dip, field[1]])
    return Datum(
        row["group"], row["uid"], row["group_kind"], hidden, np.asarray(row["contrasts"]), joint
    )


def evidence(root, shard):
    c.require(
        c.digest(root / "evidence/trial.md")
        == TRIAL
        == c.digest(Path(__file__).with_name("TRIAL.md")),
        "Different plan",
    )
    frozen = c.read(root / f"records/encoder{shard}.json", FROZEN[shard])
    fields = c.read(root / f"records/field{shard}.json", GRAM[shard])
    c.require(
        frozen["read"] == fields["inputs"] == encode.READ[shard]
        and frozen["program"] == c.digest(encode.__file__)
        and frozen["model"] == c.digest(encode.model.__file__)
        and frozen["source"] == measure.BASE
        and fields["program"] == c.digest(surfaces.__file__)
        and frozen["pilot_parity"] < 1.0e-9
        and fields["max_error"] < 1.0e-8,
        "Invalid reference",
    )
    return frozen, fields


def load(root, work, shard):
    frozen, fields = evidence(root, shard)
    encoded = work / f"enc{shard}v1/frozen.npz"
    file = work / f"field{shard}v1/gram.npy"
    c.require(
        c.digest(encoded) == frozen["sha"] and c.digest(file) == fields["sha"], "Changed reference"
    )
    a = np.load(file, mmap_mode="r", allow_pickle=False)
    rows = encode.inputs(root, work / f"raw{shard}v1", shard)
    with np.load(encoded, allow_pickle=False) as fp:
        values = {k: fp[k] for k in fp.files}
    np.testing.assert_array_equal(values["uids"], [r["uid"] for r in rows])
    out = {k: [] for k in TASKS}
    i = j = k = 0
    for r, n, m in zip(rows, values["atoms"], values["sites"], strict=True):
        width = 2 * (n + 1) ** 2
        gram = a[k : k + width].reshape(2, n + 1, n + 1)
        item = summarize(r, values["features"][j : j + m], values["q"][i : i + n], gram)
        if item.kind in TASKS:
            out[item.kind].append(item)
        i += n
        j += m
        k += width
    c.require(
        i == len(values["q"]) and j == len(values["features"]) and k == len(a), "Incomplete series"
    )
    return out


def fit(data):
    x = np.vstack([d.hidden for d in data]) / np.sqrt(SIZE)
    w = []
    report = {}
    for key in TARGETS:
        symbols = []
        labels = []
        for d in data:
            n = len(d.target)
            a, b = (np.eye(n) / n, d.target / n) if key == "Q" else d.quadratic()
            symbols.append(a @ d.hidden / np.sqrt(SIZE))
            labels.append(b)
        h, r = regularize(x.T @ np.vstack(symbols), x.T @ np.concatenate(labels))
        w.append(h)
        report[key] = r
    return np.stack(w, axis=1), report


def signature():
    return dict(
        readout=c.digest(__file__),
        protocol=TRIAL,
        encoder=c.digest(encode.__file__),
        roles=c.digest(roles.__file__),
        train_descriptors=FROZEN[1],
        train_fields=GRAM[1],
        size=SIZE,
        limits=LIMITS.tolist(),
        source=measure.BASE,
    )


def array_digest(array):
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes(order="C")).hexdigest()
