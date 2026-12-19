"""Generate one effective charge table per graph and per frozen model, with no coordinates."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from medium.batch import infer
from medium.fit import FROZEN
from medium.shards import load
from medium.static_tables import charge_checks
from multiframe import freeze, latent, replay
from nonbonded.identity import digest, save
from predict import graph
from routed.review_routes import frozen

PROFILES = ("b8m", "r1", "m24")


@torch.inference_mode()
def generate(rows, b8m, r1, choice, *, control=None):
    if len({r["uid"] for r in rows}) != len(rows) or any(
        set(r) != {"z", "uid", "graph", "net"} for r in rows
    ):
        raise ValueError("Expected only unique graph features")
    graphs = [graph(r["z"], r["graph"]) for r in rows]
    elements = sorted({z for r in rows for z in r["z"]})
    origin, weights = choice
    roots = {"b8m": b8m, "r1": r1}
    out, checks = {}, {}
    for k in PROFILES:
        start = time.monotonic()
        base = origin if k == "m24" else k
        model, info = load(
            roots[base] / "shards/b8m", elements, "effective", expected_hash=latent.MODELS[base]
        )
        if k == "m24":
            replay.apply(model, weights)
        charges = []
        worst = 0.0
        blocks = 0
        for group, result in infer(model, graphs):
            for g, t in zip(group, result, strict=True):
                if set(t) != {"effective"}:
                    raise ValueError("Unexpected head")
                q = t["effective"]
                worst = max(worst, charge_checks(q, rows[len(charges)], g))
                charges.append(q.numpy().copy())
            blocks += 1
        if len(charges) != len(rows):
            raise ValueError("Missing table")
        out[k] = np.concatenate(charges)
        checks[k] = dict(
            manifest=latent.MODELS[base],
            elements=elements,
            parameters=info["retained"],
            graphs=len(charges),
            blocks=blocks,
            error=worst,
            seconds=time.monotonic() - start,
        )
        print("tables", k, checks[k], flush=True)
        del model
    if control is not None:
        start = time.monotonic()
        models, hashes = frozen(control)
        if any(hashes[k] != v for k, v in FROZEN.items()):
            raise ValueError("Stale controls")
        charges = []
        worst = 0.0
        for g, r in zip(graphs, rows, strict=True):
            q = models["b7s"](g)
            worst = max(worst, charge_checks(q, r, g))
            charges.append(q.numpy().copy())
        out["b7s"] = np.concatenate(charges)
        checks["b7s"] = dict(
            source=hashes["b7s"], error=worst, graphs=len(charges), seconds=time.monotonic() - start
        )
        print("control", checks["b7s"], flush=True)
    out["n"] = np.array([len(r["z"]) for r in rows], np.int64)
    return out, checks


def write(path, rows, stamp, b8m, r1, work, *, control=None):
    choice = freeze.require(work)
    out, checks = generate(rows, b8m, r1, choice, control=control)
    np.savez(path, **out)
    return save(
        path.with_suffix(".json"),
        dict(
            input=stamp,
            source=digest(Path(__file__)),
            release=freeze.OUT,
            records=[r["uid"] for r in rows],
            checks=checks,
            arrays=digest(path),
        ),
    )


def open_tables(path, rows, stamp, *, control=False):
    from nonbonded.identity import read

    if not freeze.OUT:
        raise ValueError("Unsigned release")
    h = read(path.with_suffix(".json"), stamp)
    if (
        h["source"] != digest(Path(__file__))
        or h["release"] != freeze.OUT
        or h["records"] != [r["uid"] for r in rows]
        or h["arrays"] != digest(path)
    ):
        raise ValueError("Changed export")
    with np.load(path, allow_pickle=False) as f:
        out = dict(f)
    n = out.pop("n")
    np.testing.assert_array_equal(n, [len(r["z"]) for r in rows])
    if set(out) != set(PROFILES) | ({"b7s"} if control else set()) or any(
        len(v) != n.sum() or not np.isfinite(v).all() for v in out.values()
    ):
        raise ValueError("Missing or nonfinite prediction")
    offsets = np.cumsum(n) - n
    result = {}
    for i, r in enumerate(rows):
        s = slice(offsets[i], offsets[i] + n[i])
        charges = {k: v[s] for k, v in out.items()}
        if any(abs(q.sum() - r["net"]) > 1.0e-10 for q in charges.values()):
            raise ValueError("Wrong charge total")
        result[r["uid"]] = charges
    return result, h
