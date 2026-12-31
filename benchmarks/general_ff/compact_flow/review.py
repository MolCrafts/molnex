"""Test a small stand-alone flow reader against the preregistered historical controls."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.sparse.csgraph import shortest_path

from compact_flow import fit, model
from compact_prior import archive
from compact_response import encoder
from compression import measure
from field_response.common import require
from nonbonded.identity import digest, read, save
from predict import graph

RECORD = "66acd00d8e872468a6e2b33d9ee4d915b6d56f7453f989f1e19a0aad141ce319"
PARENT = "d1ff5028fd9f7caa3306052025b731d438d8d14bb1ffe8294b16c21702e7cf8c"
COMPACT = "67a614a1855bd2b654a0216246cb1ae4d822747045b6bd5239ae63c445f87e1b"


def load(root, student):
    p = root / "records/flow.npz"
    rule = read(p.with_suffix(".json"), RECORD)
    require(
        digest(p) == rule["arrays"]
        and digest(fit.__file__) == rule["program"]
        and digest(model.__file__) == rule["head"]
        and rule["spec"] == fit.SPEC == digest(root / "evidence/spec.md"),
        "Changed calibration",
    )
    base = encoder.prior(student)
    structure = SimpleNamespace(
        core=base.core, physical=base, effective=SimpleNamespace(layers=base.layers)
    )
    with np.load(p, allow_pickle=False) as d:
        nets = {}
        for k in model.MODES:
            selected = rule["selected"][k]
            v = {name.split(".")[1]: d[name] for name in d if name.startswith(k + ".")}
            m = model.Flow(structure, k, **v)
            require(
                archive.params(m) == rule["candidates"][k][selected]["params"], "Unexpected budget"
            )
            nets[k] = m
    return nets


def reload(net, path):
    state = {k: v.detach().cpu().contiguous().clone() for k, v in net.state_dict().items()}
    torch.save(dict(arm=net.arm, source=RECORD, weights=state), path)
    value = torch.load(path, map_location="cpu", weights_only=True)
    require(value["arm"] == net.arm and value["source"] == RECORD, "Model changed")
    full = archive.shards.skeleton(archive.ELEMENTS, "joint")
    parts = {k: torch.zeros_like(v) for k, v in state.items() if k in {"site", "atom", "bond"}}
    m = model.Flow(full, net.arm, **parts)
    m.load_state_dict(value["weights"], strict=True, assign=True)
    return m.eval().requires_grad_(False)


def permutation(g, rng):
    order = torch.from_numpy(rng.permutation(len(g["z"])))
    bonds = g["pairs"]
    i = torch.from_numpy(rng.permutation(len(bonds)))
    swap = torch.from_numpy(rng.random(len(bonds)) < 0.5)
    pairs = torch.argsort(order)[bonds[i]]
    pairs[swap] = pairs[swap].flip(1)
    values = {k: g[k][order] for k in ("node", "formal", "equivalent", "z")}
    values.update(pairs=pairs, edge=g["edge"][i])
    return values, order.numpy()


def controls(net, graphs, table):
    rng = np.random.default_rng(130)
    shuffled, orders = zip(*(permutation(g, rng) for g in graphs[:24]), strict=True)
    idx = []
    for order in orders:
        idx.extend((order + len(idx)).tolist())
    swapped = measure.forward(net, shuffled, 1)
    drift = float(np.max(abs(swapped - table[idx])))
    require(drift < 1.0e-9, "Changed batch, map, bond direction or reload")
    return drift


def diameter(g):
    n = len(g["z"])
    a = np.zeros((n, n))
    i, j = g["pairs"].numpy().T
    a[i, j] = a[j, i] = 1
    v = shortest_path(a, directed=False, unweighted=True)
    require(np.isfinite(v).all(), "Disconnected graph")
    return int(v.max())


def compare(table, prop, z, items, geoms, old, teacher, prior):
    current = measure.scores(table, items, geoms)
    by = measure.aggregate(items, geoms, current, old)
    first = np.asarray([r["poses"][0] for r in items])

    for k, m in (
        ("span_lt10", prop < 10),
        ("span_10_14", (prop >= 10) & (prop < 15)),
        ("span_15", prop >= 15),
    ):
        by[k] = measure.summary(current[0][first[m]], old[0][first[m]])
    y = (table - prior)[:, :2]
    target = (teacher - prior)[:, :2]
    p = measure.charges(table, teacher, z)
    scalars = (target * y).sum(0)
    truth = np.linalg.norm(target, axis=0)
    amp = np.linalg.norm(y, axis=0)
    return dict(
        metrics=by,
        drift=p,
        amplitude=(amp / truth).tolist(),
        cosine=(scalars / np.maximum(amp * truth, 1e-20)).tolist(),
    )


def controls_data(source, student, n):
    old = read(source / "records/measured.json", PARENT)["results"]
    compact = read(student / "records/review.json", COMPACT)["results"]
    out = {}
    for k in ("full", "prior", "direct", "latent", "both32"):
        path = (source if k in old else student) / f"records/tables-{k}.npy"
        require(
            digest(path) == (old if k in old else compact)[k]["tables"],
            "Changed teacher or controls",
        )
        out[k] = np.load(path, allow_pickle=False)[:n]
    return out


@torch.inference_mode()
def run(a):
    entries, frames = measure.study(a.source)
    graphs = [graph(r["z"], r["graph"]) for r in entries]
    xyz = measure.geometry(entries, frames, graphs)
    z = np.concatenate([r["z"] for r in entries])
    ref = controls_data(a.source, a.student, len(z))
    teacher = ref["full"]
    old = measure.scores(teacher, entries, xyz)
    nets = load(a.root, a.student)
    for k, net in nets.items():
        ref[k] = measure.forward(net, graphs, 1024)
    results = {}
    prop = np.array([diameter(g) for g in graphs])
    for k, table in ref.items():
        scores = compare(table, prop, z, entries, xyz, old, teacher, ref["prior"])
        scores["charge"] = measure.check(table, graphs)
        if k in model.MODES:
            path = a.root / f"records/{k}.pt"
            m = reload(nets[k], path)
            scores["verification"] = controls(m, graphs, table)
            scores.update(archive=digest(path), params=archive.params(m))
            delta = float(np.max(abs(table[:, 2:7] - ref["direct"][:, 2:7])))
            require(delta < 1.0e-9, "Changed noncharge head")
            scores.update(noncharge_delta=delta)
            np.save(a.root / f"records/tables-{k}.npy", table)
            scores["tables"] = digest(a.root / f"records/tables-{k}.npy")
        m = scores["metrics"]
        r = m["first"]["r1_full"]
        print(
            k,
            *[
                round(m[b]["r1_full"]["error_D"]["mean"], 4)
                for b in ("first", "second", "response")
            ],
            r["increased_05"],
            round(r["worst_increase_D"], 3),
            flush=True,
        )
        results[k] = scores
    print(
        save(
            a.root / "records/review.json",
            dict(
                models=results, code=digest(__file__), plan=RECORD, parent=PARENT, compact=COMPACT
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "student"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
