"""Measure and select graph-only projections against the internal field. Never loads QM labels."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

from bonded_profiles import models, targets
from bonded_profiles import physics as h
from bonded_profiles import projection as p
from field_response.common import digest, read, require, save

FIELDS = ("energy", "component", "vector", "joint")
PROFILES = ("gaff2", "opls-aa")


def sample(rows, n):
    def key(i):
        return hashlib.sha256(("140-geometry|" + rows[i]["uid"]).encode()).digest()

    return sorted(range(len(rows)), key=key)[:n]


def geometry(root, base, split, weights, table, nets, n):
    rows = targets.roster(root, split)
    idx = sample(rows, n)
    offsets = np.cumsum([0] + [t["frames"] * len(t["z"]) for t in rows])
    path = base / split / "x.npy"
    require(
        digest(path) == read(root / "records" / (split + "-target.json"))["arrays"]["x.npy"],
        "Changed coordinates",
    )
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    graphs = models.graphs([rows[j]["smiles"] for j in idx], weights, table)
    for j, (_, g) in zip(idx, graphs, strict=True):
        z = x[offsets[j] : offsets[j + 1]].reshape(-1, len(g.z), 3)
        yield g, z, models.predict(nets, g)


def grid(profile):
    return [
        p.Settings(*settings)
        for settings in product(
            (0.0, 0.6, 1.5, 3.0, 5.0),
            ("none", "fourier", "slopes"),
            (False, True) if profile == h.OPLS else (False,),
        )
    ]


def candidates(g, x, c, table, profile, ref):
    """One design matrix and one paired nonbonded evaluation per distinct convention."""
    settings = grid(profile)
    u, z = h.design(g, x, profile)
    m = z.reshape(-1, z.shape[-1])
    result = np.zeros((len(settings), 4))
    for adj in sorted({s.adjust_sigma for s in settings}):
        idx = [j for j, s in enumerate(settings) if s.adjust_sigma == adj]
        target = p.target_graph(g, profile, table, adj)
        nb, f = h.nonbonded(target, x, profile)
        coeff = np.stack([p.project(g, c, profile, table, settings[j])[1] for j in idx], axis=1)
        de = h.centered(u @ coeff + (nb.sum(1) - ref[0].sum(1))[:, None])
        df = m @ coeff + (f - ref[1]).reshape(-1, 1)
        a, b = np.sqrt(np.mean(de**2, axis=0)), np.sqrt(np.mean(df**2, axis=0))
        result[idx] = np.array([a, b, b * np.sqrt(3), np.hypot(a, b)]).T
        for k in (0, len(idx) - 1):
            explicit = p.metrics(ref, h.evaluate(target, x, coeff[:, k], profile))
            np.testing.assert_allclose(result[idx[k]], explicit, atol=1e-8, rtol=1e-9)
    return result


def stats(y):
    a = np.asarray(y)
    require(a.ndim == 2 and a.shape[1] == len(FIELDS) and np.isfinite(a).all(), "Invalid errors")
    return dict(
        mean=a.mean(0).tolist(),
        median=np.median(a, 0).tolist(),
        p95=np.quantile(a, 0.95, axis=0).tolist(),
        worst=a.max(0).tolist(),
    )


def choose(samples, table):
    scores = {k: [] for k in PROFILES}
    total = 0
    for i, (g, x, c) in enumerate(samples):
        ref = h.evaluate(g, x, c)
        total += len(x)
        for key in PROFILES:
            scores[key].append(candidates(g, x, c, table, h.PROFILES[key], ref))
        if not i % 32:
            print("projection", i, flush=True)
    choices, summary = {}, {}
    for key, v in scores.items():
        opts = grid(h.PROFILES[key])
        data = np.stack(v)
        result = [dict(options=asdict(t), **stats(data[:, i])) for i, t in enumerate(opts)]
        index = int(np.argmin(data[:, :, 3].mean(0)))
        summary[key] = result
        choices[key] = result[index]["options"]
        print(key, result[0]["mean"], result[index])
    return dict(graphs=len(v), frames=total, fields=FIELDS, grid=summary, selection=choices)


def audit(samples, table, settings):
    """Compare graph projection, bounded calibration and an optimistic in-sample floor."""
    scores = {k: {label: [] for label in ("graph", "refined", "lower_bound")} for k in PROFILES}
    dof = {k: [] for k in PROFILES}
    total = 0
    for j, (g, x, c) in enumerate(samples):
        ref = h.evaluate(g, x, c)
        training = tuple(a[::2] for a in ref)
        test = tuple(a[1::2] for a in ref)
        total += len(x[1::2])
        for key, bucket in scores.items():
            profile = h.PROFILES[key]
            v, y, _ = p.project(g, c, profile, table, p.Settings(**settings[key]))
            adapted = p.refine(v, x[::2], y, profile, training)
            for k, w in (("graph", y), ("refined", adapted)):
                bucket[k].append(p.metrics(test, h.evaluate(v, x[1::2], w, profile)))
            lower, rank = p.floor(v, x[1::2], y, profile, test)
            require(
                lower[-1] <= min(bucket[k][-1][-1] for k in ("graph", "refined")) + 1e-6,
                "Unreliable least squares bound",
            )
            bucket["lower_bound"].append(lower)
            dof[key].append([rank, len(y)])
        if not j % 32:
            print("representability", j, flush=True)
    result = {}
    for k, bucket in scores.items():
        means = {key: stats(v) for key, v in bucket.items()}
        base = means["lower_bound"]["mean"][-1]
        ratios = {key: means[key]["mean"][-1] / base for key in ("graph", "refined")}
        result[k] = dict(
            errors=means,
            ratio=ratios,
            near={m: v <= 1.25 for m, v in ratios.items()},
            average_rank_and_width=np.mean(dof[k], axis=0).tolist(),
        )
        print(k, ratios, flush=True)
    return dict(graphs=len(dof[k]), frames=total, fields=FIELDS, targets=result)


def code():
    names = (
        "models.py",
        "projection.py",
        "representability.py",
        "graph.py",
        "vdw.py",
        "readout.py",
        "charges.py",
        "physics.py",
    )
    return {name: digest(Path(__file__).with_name(name)) for name in names}


def selection(a):
    names = {q.parent.name: digest(q) for q in a.models}
    require(len(names) == len(a.models), "Duplicate model name")
    nets = [models.network(q, names[q.parent.name]) for q in a.models]
    table, geo, _ = models.pair_tables(a.lj)
    v = choose(geometry(a.root, a.base, "dev", a.weights, table, nets, 192), geo)
    v.update(programs=code(), models=names, scoring=digest(a.root / "evidence/scoring.md"))
    print(save(a.out, v))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "weights", "lj", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    selection(parser.parse_args())
