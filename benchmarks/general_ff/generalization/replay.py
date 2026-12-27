"""Verify development curves, re-encode the graphs and replay all eight signed optima."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from spherical import cross_distances
from spherical import evaluate as spherical_energy

from cross_domain.context import interaction
from fixed_fit.selection import audit
from generalization import channels, development
from generalization.geometry import pull
from generalization.stage import PROTOCOL
from nonbonded.identity import digest, save
from nonbonded.induction import solve

MODES = ("static", "mutual")
ARMS = tuple(
    f"{size}{ratio}_{mode}" for ratio in (25, 50) for size in ("coarse", "fine") for mode in MODES
)


def score(item):
    old, new = item["des"], item["organic"]
    expected = 0.5 * (np.array(old) + new)
    np.testing.assert_allclose(expected, [item["mae"], item["rmse"]], atol=1.0e-12, rtol=0)
    return item["mae"] + 0.5 * item["rmse"]


def choose(root):
    result, sources = audit(root, ARMS, 16384, 256, (1024, 4), score, data_key="data")
    for name, rec in result.items():
        if name.startswith("coarse"):
            if rec["weights"][512:].any():
                raise ValueError("Inactive channels changed")
            rec["weights"] = rec["weights"][:512].copy()
    return result, sources


def winners(records):
    def order(k):
        return records[k]["score"], k.startswith("fine"), "50_" in k

    return {m: min((k for k in ARMS if k.endswith("_" + m)), key=order) for m in MODES}


def evaluate(root, base, production, weights):
    transform = development.transform(root)

    def profiles(table, x):
        return {k: channels.parameters(table, x, transform, w) for k, w in weights.items()}

    cache = development.Cache(production, profiles)
    flags, records, entries = [], [], []
    for j, (g, a, b, x, label) in enumerate(development.rows(root, base)):
        left, profiles_a = cache.get(a)
        right, profiles_b = cache.get(b)
        d = cross_distances(x, len(left["z"]))
        cp = spherical_energy(
            d, dict(left, b7s=left["effective"]), dict(right, b7s=right["effective"])
        )[:, 4]
        pol = solve(left, right, x, "element", verify=(j % 13 == 0))[:, 0]
        item = dict(cp=cp, pol=pol, y=label["y"], group=np.full(len(d), j))
        for k in weights:
            one, two = profiles_a[k], profiles_b[k]
            rep, disp = interaction(one, two, d)
            if j % 13 == 0:
                swap = interaction(two, one, d.transpose(0, 2, 1))
                np.testing.assert_allclose((rep, disp), swap, atol=1.0e-10, rtol=1.0e-12)
            item[k] = rep + disp + cp + (pol if k.endswith("mutual") else 0.0)
        flags.extend([label["organic"]] * len(d))
        records.append(g["pair"])
        entries.append(item)
    output = {k: np.concatenate([row[k] for row in entries]) for k in entries[0]}
    output["domain"] = np.asarray(flags)
    if len(records) != 752 or len(flags) != 22760 or sum(flags) != 1536:
        raise ValueError("Incorrect dev set")
    return output, records, dict(graphs=len(cache.memo), error=cache.worst)


def replay(root, base, production):
    if digest(root / "evidence/training.md") != PROTOCOL:
        raise ValueError("Training protocol changed")
    selected, sources = choose(root)
    a, records, check = evaluate(
        root, base, production, {k: v["weights"] for k, v in selected.items()}
    )
    h, data = pull(root / "cache", "fitting", sources["data"])
    dev = data["dev"]
    np.testing.assert_array_equal([h["records"][i] for i in np.unique(data["pair"][dev])], records)
    for k in ("y", "domain", "cp", "pol"):
        np.testing.assert_allclose(a[k], data[k][dev], atol=1.0e-9, rtol=1.0e-13)
    report = {}
    for name, source in selected.items():
        metrics = development.scores(a[name] - a["y"], a["group"], a["domain"])
        for k, v in metrics.items():
            column = "pooled_max" if k == "maximum" else k
            np.testing.assert_allclose(v, source["metrics"][column], atol=1.0e-9, rtol=1.0e-13)
        report[name] = dict(**metrics, step=source["step"])
        print(name, report[name], flush=True)
    picked = winners(selected)
    if picked != winners(report):
        raise ValueError("Numerically ambiguous winner")
    location = root / "results/development.npz"
    np.savez(location, **a)
    print(
        picked,
        save(
            root / "results/replay.json",
            dict(
                sources=sources,
                protocol=PROTOCOL,
                program=digest(Path(__file__)),
                lookup=digest(Path(channels.__file__)),
                development=digest(Path(development.__file__)),
                scores=report,
                choice=picked,
                encoder=check,
                arrays=digest(location),
                records=records,
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "base", "production"):
        p.add_argument(name, type=Path)
    torch.set_num_threads(1)
    replay(**vars(p.parse_args()))
