"""Fit a graph scalar to a geometry-dependent polar vector. No positions at inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from field_response import common as c
from pyramidal import observations as o
from pyramidal.chemistry_n import FAMILIES

METHODS = ("A", "B", "C")
LIMIT = 0.5


@dataclass
class Dataset:
    rows: list
    state: np.ndarray
    owner: np.ndarray
    family: np.ndarray
    dev: np.ndarray
    t: np.ndarray
    y: np.ndarray
    weight: np.ndarray

    @property
    def features(self):
        return self.state / np.sqrt(o.WIDTH)


def assemble(rows, hidden):
    sizes = np.array([len(r["y"]) for r in rows])
    owner = np.repeat(np.arange(len(sizes)), sizes)
    family = np.array([FAMILIES.index(r["kind"]) for r in rows])[owner]
    dev = np.array([int(r["group"][-8:], 16) % 5 == 0 for r in rows])[owner]
    t, y = (np.concatenate([r[k] for r in rows]) for k in ("t", "y"))
    c.require(
        t.shape == y.shape == (len(owner),)
        and sizes.min() > 0
        and np.isfinite(hidden).all()
        and hidden.shape == (len(owner), o.WIDTH)
        and np.isfinite(t).all()
        and np.isfinite(y).all()
        and np.max(abs(t)) <= 1 + 1.0e-12,
        "Feature shape or scale mismatch",
    )
    return Dataset(rows, hidden, owner, family, dev, t, y, 1.0 / sizes[owner])


def load(root, path, pin, part, pilot=False):
    proof = c.read(path / "proof.json", pin)
    c.require(
        all(proof[k] == v for k, v in o.signature().items())
        and proof["shard_error"] < 1.0e-9
        and proof["gram_error"] < 1.0e-8
        and proof["part"] == part
        and proof["pilot"] == pilot
        and c.digest(path / "hidden.npy") == proof["hidden"],
        "Changed descriptors",
    )
    items = o.lookup(root, part)
    rows = c.read(path / "records.json", proof["records"])["rows"]
    if pilot:
        items = [r for fam in FAMILIES for r in [v for v in items if v["family"] == fam][:6]]
    rejected = proof["rejected"]
    c.require(
        set(rejected) <= {r["uid"] for r in items}
        and all(e["longest"] >= 2.8 or e["shortest"] <= 0.55 for e in rejected.values()),
        "Unknown omitted row",
    )
    items = [r for r in items if r["uid"] not in rejected]
    for x, y in zip(items, rows, strict=True):
        c.require(
            x["uid"] == y["uid"]
            and x["group"] == y["group"]
            and x["family"] == y["kind"]
            and y["positions"] == [s[1] for s in x["sites"]],
            "Changed group",
        )
    state = np.load(path / "hidden.npy", allow_pickle=False)
    return assemble(rows, state)


def slope(t, y, w):
    den = (t * w) @ t
    c.require(den > 1.0e-12, "Missing geometric excitation")
    return float((t * w) @ y / den)


def solve(data, mask):
    c.require(
        mask.dtype == bool and mask.shape == data.t.shape and mask.any(), "Bad training slice"
    )
    family = data.family[mask]
    x = data.features[mask]
    t, y, w = (a[mask] for a in (data.t, data.y, data.weight))
    a = slope(t, y, w)
    b = []
    for i in range(len(FAMILIES)):
        where = family == i
        b.append(slope(t[where], y[where], w[where]))
    # Eliminate the intercept analytically with weights proportional to w*t^2.
    # The observation being fitted is y, never y/t near a plane.
    loc = np.average(x, axis=0, weights=t * t * w)
    design = (x - loc) * t[:, None]
    m = design.T @ (w[:, None] * design)
    alpha = float(m.trace() / len(m))
    c.require(alpha > 1.0e-14, "Empty graph descriptors")
    matrix = m + alpha * np.eye(len(m))
    rhs = design.T @ (w * (y - a * t))
    v = np.linalg.solve(matrix, rhs)
    err = float(np.linalg.norm(matrix @ v - rhs) / max(np.linalg.norm(rhs), 1.0e-12))
    c.require(err < 1.0e-9, "Unconverged linear solve")
    return dict(A=[a], B=b, C=[float(a - loc @ v), *v.tolist()]), dict(alpha=alpha, error=err)


def infer(model, mode, family, hidden):
    """Only an active branch's graph parameters are needed to compute gamma."""
    w = np.asarray(model, dtype=float)
    groups = np.asarray(family)
    c.require(
        mode in METHODS
        and groups.ndim == 1
        and groups.dtype.kind in "iu"
        and groups.size
        and groups.min() >= 0
        and groups.max() < len(FAMILIES)
        and w.shape == ({"A": 1, "B": len(FAMILIES), "C": o.WIDTH + 1}[mode],)
        and np.isfinite(w).all(),
        "Wrong model or family",
    )
    if mode == "A":
        values = np.full(len(groups), w[0])
    elif mode == "B":
        values = w[groups]
    else:
        x = np.asarray(hidden)
        c.require(
            x.shape == (len(groups), o.WIDTH) and np.isfinite(x).all(), "Wrong graph features"
        )
        values = w[0] + (x / np.sqrt(o.WIDTH)) @ w[1:]
    return np.clip(values, -LIMIT, LIMIT)


def evaluate(d, fit, mask):
    out = {}
    for name in METHODS:
        gamma = infer(fit[name], name, d.family, d.state)
        residual = abs(d.y - gamma * d.t)
        ratios = []
        groups = {}
        for i, k in enumerate(FAMILIES):
            idx = mask & (d.family == i)
            w = d.weight[idx]
            base = float(np.average(abs(d.y[idx]), weights=w))
            value = float(np.average(residual[idx], weights=w))
            groups[k] = dict(n=round(float(w.sum())), base=base, fitted=value, ratio=value / base)
            ratios.append(value / base)
        out[name] = dict(
            groups=groups,
            score=float(np.mean(ratios)),
            clips=int(np.sum(abs(gamma[mask]) == LIMIT)),
        )
    selected = METHODS[0]
    for k in METHODS[1:]:
        if out[k]["score"] <= 0.90 * out[selected]["score"]:
            selected = k
    return selected, out
