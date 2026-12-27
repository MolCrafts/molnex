"""Paired, molecule-weighted energy and force checks on the fixed #140 census."""

from __future__ import annotations

import argparse
import subprocess
from collections import Counter
from copy import copy
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import chemistry
from bonded_profiles import (
    graph,
    models,
    targets,
    vdw,
)
from bonded_profiles import (
    physics as h,
)
from bonded_profiles import (
    projection as p,
)
from bonded_profiles import (
    representability as rep,
)
from field_response.common import digest, read, require, save

ORDER = ("energy", "force_component")
MM = "MMFF94s"
METHODS = ("prior", "internal", *rep.PROFILES, MM)


def mmff(mol, x, verify=False):
    m = copy(mol)
    m.coords = np.ascontiguousarray(x[0], dtype=float)
    try:
        engine = chemistry.potential(m, MM)
    except chemistry.TypingError:
        return None
    values = [engine.evaluate(np.ascontiguousarray(row, dtype=float).ravel()) for row in x]
    energy = np.array([e for e, _ in values])
    force = np.stack([f for _, f in values])
    require(
        force.shape == x.shape and np.isfinite(energy).all() and np.isfinite(force).all(),
        "Invalid MMFF output",
    )
    if verify:
        m.coords = np.ascontiguousarray(x[-1], dtype=float)
        e, f = chemistry.potential(m, MM).evaluate(m.coords.ravel())
        np.testing.assert_allclose(e, energy[-1], atol=1e-8)
        np.testing.assert_allclose(f, force[-1], atol=1e-8)
        v = np.random.default_rng(140).normal(size=x[-1].shape)
        v /= np.linalg.norm(v)
        eps = 1e-5
        steps = [engine.evaluate((x[-1] + s * eps * v).ravel())[0] for s in (1, -1)]
        np.testing.assert_allclose(
            (steps[0] - steps[1]) / (2 * eps), -(force[-1] * v).sum(), atol=1e-4, rtol=1e-5
        )
    return energy[:, None], force


def errors(e, f, out):
    a = h.centered(out[0].sum(1) - e)
    b = out[1] - f
    return np.sqrt([(a * a).mean(), (b * b).mean()])


def summaries(values, weights, ids):
    y = np.array(values)
    require(y.shape == weights.shape and np.all(np.isfinite(y)), "Invalid scores")
    return dict(
        mean=y.mean(0).tolist(),
        median=np.median(y, 0).tolist(),
        p95=np.quantile(y, 0.95, axis=0).tolist(),
        worst=y.max(0).tolist(),
        worst_ids=[ids[i] for i in y.argmax(axis=0)],
        pooled=np.sqrt((weights * y**2).sum(0) / weights.sum(0)).tolist(),
    )


def paired(a, b):
    d = np.array(a) - np.array(b)
    rng = np.random.default_rng(140)
    boot = np.concatenate([d[rng.integers(len(d), size=(64, len(d)))].mean(1) for _ in range(64)])
    bounds = np.quantile(boot, [0.025, 0.975], axis=0)
    return dict(
        mean=d.mean(0).tolist(),
        ci=bounds.T.tolist(),
        wins=(d < 0).sum(0).tolist(),
        both=bool((bounds[1] < 0).all()),
    )


def report(rows, methods):
    ids = [r[0] for r in rows]
    weights = np.array([r[1] for r in rows])
    values = {k: np.stack([r[2][k] for r in rows]) for k in methods}
    base = MM if MM in methods else "prior"
    return dict(
        graphs=len(rows),
        frames=int(weights[:, 0].sum()),
        atoms=int(weights[:, 1].sum() // 3),
        methods={k: summaries(y, weights, ids) for k, y in values.items()},
        control=base,
        deltas={k: paired(values[k], values[base]) for k in ("internal", *rep.PROFILES)},
    )


def evaluate(data, weights, tables, nets, settings, limit=None):
    table, geo, support = tables
    trainless = {key for key, v in support.items() if not v}
    rows = data.rows[:limit]
    collection = models.graphs([r["smiles"] for r in rows], weights, table)
    groups = {k: [] for k in ("all", "qualified")}
    unsupported = 0
    missing = Counter()
    types = Counter()
    terms = Counter()
    flagged = 0
    checked = 0
    imbalance = qabs = 0
    for i, (row, (mol, g)) in enumerate(zip(rows, collection, strict=True)):
        x, e, f = data[i]
        require(np.array_equal(row["z"], g.z), "Wrong atom map")
        qabs = max(qabs, float(abs(g.charge).max()))
        imbalance = max(imbalance, abs(float(g.charge.sum())))
        labels = [vdw.NAMES[j] for j in g.types]
        types.update(labels)
        missing.update(set(labels).intersection(trainless))
        unsupported += int(bool(set(labels) & trainless))
        for key in ("bond", "angle", "proper", "improper"):
            terms[key] += len(getattr(g, key).index)
            terms[key + "_classes"] += getattr(g, key).count
        terms["one_four"] += int(g.onefour.sum())
        terms["nonbonded"] += len(g.pairs)
        c = models.predict(nets, g)
        out = {"prior": h.evaluate(g, x, h.prior(g)), "internal": h.evaluate(g, x, c)}
        for k in rep.PROFILES:
            profile = h.PROFILES[k]
            v, y, _ = p.project(g, c, profile, geo, p.Settings(**settings[k]))
            out[k] = h.evaluate(v, x, y, profile)
        ctrl = mmff(mol, x, verify=checked < 8)
        if ctrl is not None:
            out[MM] = ctrl
            checked += 1
        keep = h.label_quality(x, f)
        flagged += int((~keep).sum())
        require(keep.sum() >= 2, "Insufficient valid labels")
        for label, idx in (("all", slice(None)), ("qualified", keep)):
            scores = {
                k: errors(e[idx], f[idx], (val[0][idx], val[1][idx])) for k, val in out.items()
            }
            groups[label].append((row["uid"], (len(e[idx]), f[idx].size), scores))
        if not i % 256:
            print("graphs", i, "flagged", flagged, "MMFF", checked, flush=True)
    result = dict(
        quantities=ORDER,
        net_charge=imbalance,
        max_abs_charge=qabs,
        graphs_with_unfitted_lj=unsupported,
        unfitted_lj=dict(missing),
        lj_types=dict(types),
        terms=dict(terms),
        flagged=flagged,
        unsupported_mmff=len(rows) - checked,
    )
    for key, group in groups.items():
        result[key] = report(group, METHODS[:-1])
        common = [r for r in group if MM in r[2]]
        if common:
            result[key + "_common"] = report(common, METHODS)
        print(key, {k: v["mean"] for k, v in result[key]["methods"].items()}, flush=True)
        if common:
            print(MM, result[key + "_common"]["methods"][MM]["mean"], len(common))
    return result


def signature(root):
    return dict(
        census=targets.CENSUS,
        lj=graph.LJ_DIGEST,
        programs=rep.code(),
        assessment=digest(__file__),
        targets=digest(targets.__file__),
        protocols={
            k: digest(root / "evidence" / (k + ".md"))
            for k in ("spec", "calibration", "projections", "scoring")
        },
        molpy=mp.__version__,
    )


def lock(root, choice):
    cfg = read(choice)
    require(
        cfg["programs"] == rep.code() and cfg["scoring"] == digest(root / "evidence/scoring.md"),
        "Changed projection",
    )
    folder = root / "models"
    folder.mkdir(exist_ok=True)
    payload = {}
    for k, v in cfg["models"].items():
        require(
            k.isalnum()
            and read(root / k / "result.json")["model"] == v
            and digest(root / k / "selected.pt") == v,
            "Unverified model",
        )
        out = folder / (k + ".pt")
        subprocess.run(["rsync", "-pc", "--", str(root / k / "selected.pt"), str(out)], check=True)
        require(digest(out) == v, "Corrupt model")
        payload[out.name] = v
    proof = dict(
        **signature(root), models=payload, settings=cfg["selection"], selection=digest(choice)
    )
    print(save(root / "records/lock.json", proof))


def assess(a):
    held = a.split == "confirmation"
    if held:
        lockfile = a.root / "records/lock.json"
        proof = read(lockfile)
        require(
            all(proof[k] == v for k, v in signature(a.root).items())
            and a.limit is None
            and a.choice is None,
            "Changed confirmation",
        )
        nets = [
            models.network(a.root / "models" / k, v) for k, v in sorted(proof["models"].items())
        ]
        settings = proof["settings"]
        stamp = digest(lockfile)
    else:
        cfg = read(a.choice)
        nets = [
            models.network(a.root / k / "selected.pt", v) for k, v in sorted(cfg["models"].items())
        ]
        settings = cfg["selection"]
        stamp = digest(a.choice)
    t = models.pair_tables(a.lj)
    data = targets.Targets(a.root, a.base, a.split)
    summary = evaluate(data, a.weights, t, nets, settings, a.limit)
    print(save(a.out, dict(split=a.split, stamp=stamp, assessment=digest(__file__), **summary)))


def projection_audit(a):
    lockfile = a.root / "records/lock.json"
    proof = read(lockfile)
    require(all(proof[k] == v for k, v in signature(a.root).items()), "Changed audit")
    nets = [models.network(a.root / "models" / k, v) for k, v in sorted(proof["models"].items())]
    table, geo, _ = models.pair_tables(a.lj)
    sample = rep.geometry(a.root, a.base, "confirmation", a.weights, table, nets, 128)
    result = rep.audit(sample, geo, proof["settings"])
    print(save(a.out, dict(lock=digest(lockfile), **result)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    seal = cmd.add_parser("lock")
    seal.add_argument("root", type=Path)
    seal.add_argument("choice", type=Path)
    for task in ("score", "bound"):
        q = cmd.add_parser(task)
        for name in ("root", "base", "weights", "lj", "out"):
            q.add_argument(name, type=Path)
        if task == "score":
            q.add_argument("split", choices=["dev", "confirmation"])
            q.add_argument("--choice", type=Path)
            q.add_argument("--limit", type=int)
    a = parser.parse_args()
    if a.command == "lock":
        lock(a.root, a.choice)
    elif a.command == "score":
        assess(a)
    else:
        projection_audit(a)
