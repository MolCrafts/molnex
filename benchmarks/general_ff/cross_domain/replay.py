"""Verify both checkpoints and reproduce every development metric from the source graphs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from spherical import cross_distances

from cross_domain.context import WIDTH, hidden, interaction, parameters
from medium.shards import load
from nonbonded.baseline import static, tables
from nonbonded.descriptors import interaction as legacy
from nonbonded.descriptors import parameters as previous
from nonbonded.identity import digest, read, save
from nonbonded.induction import solve
from nonbonded.results import describe, pair_columns
from nonbonded.sealed import require
from nonbonded.sources import groups
from nonbonded.tables import MANIFEST
from reference import ELEMENTS

CACHE = "ea29164ca9573f618495c79ea1c144c70dd40b01af069f7062c369ea03ec05a5"
MODES = ("static", "mutual")
STEPS = 8192


def projection(root):
    folder = root / "cache"
    info = read(folder / "fitting.json", CACHE)
    path = folder / "projection.npz"
    if digest(path) != info["projection"]:
        raise ValueError("Projection changed")
    with np.load(path) as f:
        return dict(f)


def choose(root, verify=False):
    folder = root / "results"
    data = read(folder / "selected.json")
    history = read(folder / "history.json", data["history"])
    approval = read(root / "evidence/approval.json")
    key = approval["key"]
    latest = read(folder / "latest.json")
    if (
        latest["step"] != STEPS
        or digest(folder / latest["file"]) != latest["digest"]
        or data["key"] != key
        or history["key"] != key
        or approval["config"]["task"]["data"] != CACHE
    ):
        raise ValueError("Different run")
    records = history["history"]
    if [r["step"] for r in records] != list(range(128, STEPS + 1, 128)):
        raise ValueError("Partial development reports")
    result = {}
    for i, mode in enumerate(MODES):
        item = data["candidates"][mode]
        best = min(records, key=lambda r: r["validation"][mode]["score"])
        if best["step"] != item["step"] or best["validation"][mode]["score"] != item["score"]:
            raise ValueError("Changed selection")
        for r in records:
            v = r["validation"][mode]
            if v["score"] != v["mae"] + 0.5 * v["rmse"]:
                raise ValueError("Incorrect rule")
        w = np.asarray(item["weights"])
        if w.shape != (WIDTH, 4) or not np.isfinite(w).all():
            raise ValueError("Parameters")
        if verify:
            state = torch.load(
                folder / f"state-{item['step']}.pt", weights_only=True, map_location="cpu"
            )
            if state["key"] != key or state["step"] != item["step"]:
                raise ValueError("Bad checkpoint")
            np.testing.assert_array_equal(state["state"][0][:, i, :].numpy(), w)
        result[mode] = dict(**item, metrics=best["validation"][mode])
    return result


def generate(rows, model, transform, choice, old):
    for k, s in rows.items():
        t, x = hidden(s, model)
        for f in ("q", "core", "grid", "effective"):
            np.testing.assert_allclose(t[f], s[f], atol=1e-10, rtol=0)
        profiles = {}
        for mode in MODES:
            profiles[mode] = parameters(t, x, transform, np.asarray(choice[mode]["weights"]))
            profiles["old_" + mode] = previous(t, np.asarray(old[mode]["weights"]))
        yield k, dict(s, variants=profiles)


def evaluate(a, b, x, verify):
    d = cross_distances(x, len(a["q"]))
    cp = static(a, b, d)[0]
    induction = solve(a, b, x, "element", verify)[:, 0]
    scores = {}
    for method, sa in a["variants"].items():
        sb = b["variants"][method]
        if method.startswith("old"):
            rep, disp = legacy(sa, sb, d)
            energy = (rep + disp).sum((1, 2))
        else:
            rep, disp = interaction(sa, sb, d)
            energy = rep + disp
            if verify:
                other = interaction(sb, sa, d.transpose(0, 2, 1))
                np.testing.assert_allclose(energy, sum(other), atol=1e-9, rtol=0)
        scores[method] = energy + cp + (induction if method.endswith("mutual") else 0.0)
    return scores


def replay(root, base, production):
    selected = choose(root, verify=True)
    old = require(base)
    transform = projection(root)
    model, _ = load(production / "shards/b8m", ELEMENTS, "joint", expected_hash=MANIFEST)
    tbl = tables(base)
    roster = []
    for m, x, ref in groups(base, "des", choose={"dev"}, labels=True):
        if all(k in tbl and len(tbl[k]["q"]) > 1 for k in (m["left"], m["right"])):
            roster.append((m, x, ref["total"]))
    actual = {v[k]: tbl[v[k]] for v, _, _ in roster for k in ("left", "right")}
    sites = dict(generate(actual, model, transform, selected, old))
    rows = []
    for j, (r, x, y) in enumerate(roster):
        energies = evaluate(sites[r["left"]], sites[r["right"]], x, j % 13 == 0)
        rows.append(dict(y=y, group=np.full(len(y), j), **energies))
    d = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if len(roster) != 240 or len(d["y"]) != 21224:
        raise ValueError("Different development split")
    ref = d["y"]
    result = {}
    for k in energies:
        current = selected[k] if k in MODES else old[k[4:]]
        report = current["metrics"]
        err = d[k] - ref
        stats = describe(err, pair_columns(err, d["group"]))
        for key, tag in (
            ("mae", "pair_mae"),
            ("rmse", "mean_pair_rmse"),
            ("pooled_mae", "pooled_mae"),
            ("p95", "p95"),
            ("pooled_max", "maximum"),
        ):
            np.testing.assert_allclose(stats[tag], report[key], atol=1.0e-9, rtol=0)
        stats.update(score=current["score"], step=current["step"])
        for name, mask in (
            ("attractive", ref <= 0),
            ("weak", (ref > 0) & (ref <= 10)),
            ("repulsive", ref > 10),
        ):
            stats[name] = dict(
                rows=int(mask.sum()), bias=float(err[mask].mean()), mae=float(abs(err[mask]).mean())
            )
        result[k] = stats
        print(
            k,
            stats["step"],
            stats["pair_mae"],
            stats["mean_pair_rmse"],
            stats["score"],
            stats["attractive"],
            stats["repulsive"],
            flush=True,
        )
    folder = root / "results"
    print(
        save(
            folder / "replay.json",
            dict(
                scores=result,
                cache=CACHE,
                selection=digest(folder / "selected.json"),
                program=digest(Path(__file__)),
                rows=len(ref),
                records=len(rows),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "production"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    replay(a.root, a.base, a.production)
