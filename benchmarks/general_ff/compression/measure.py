"""Compare compressed tables, holding graph identities, references and geometries fixed."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import axes
from compression import activations as act
from compression import panel, prune
from field_response.common import require
from medium import batch
from nonbonded.identity import digest, read, save
from paired_response.pairs import rotation
from predict import axes_for, graph
from reference import DEBYE

PANEL = "667a2dbb3a41d54f3c91d6a6472e84682c3501253afe8d39c537a8bb54625dbe"
METHODS = ("r1", "r1_direct", "r1_full")


def study(root):
    path = root / "records/panel.json"
    data = read(path, PANEL)
    require(
        data["program"] == digest(panel.__file__)
        and data["arrays"] == digest(path.with_suffix(".npz")),
        "Panel input changed",
    )
    return data["graphs"], data["frames"]


@torch.inference_mode()
def forward(net, graphs, cap):
    cols = []
    for block in batch.blocks(graphs, cap):
        p = net(batch.pack(block), reference=True)
        q = p["physical"]
        value = torch.column_stack(
            (
                p["effective"],
                q["charge"],
                q["coefficients"],
                q["shell_population"],
                q["shell_inverse_width"],
            )
        )
        require(
            value.shape[1] == 17
            and torch.isfinite(value).all()
            and (q["valence"] > 0).all()
            and (q["shell_inverse_width"] > 0).all(),
            "Invalid values",
        )
        cols.append(value.numpy())
    return np.concatenate(cols)


def check(tables, graphs):
    worst = 0.0
    start = 0
    for g in graphs:
        n = len(g["z"])
        y = tables[start : start + n]
        a = g["equivalent"].numpy()
        ids = np.argsort(a)
        mask = np.diff(a[ids]) == 0
        drift = np.max(abs(y[:, :2].sum(0) - float(g["formal"].sum())))
        tie = abs(np.diff(y[ids, :7], axis=0)[mask]).max(initial=0)
        worst = max(worst, drift, tie)
        start += n
    require(start == len(tables) and worst < 1e-9, "Conservation or equivalent atoms failed")
    return worst


def describe(t):
    require(len(t) > 0 and np.isfinite(t).all(), "No finite observations")
    return dict(
        n=len(t),
        mean=float(t.mean()),
        rms=float(np.sqrt(np.mean(t**2))),
        p95=float(np.quantile(t, 0.95)),
        p99=float(np.quantile(t, 0.99)),
        maximum=float(t.max()),
    )


def charges(current, baseline, z):
    delta = abs(current[:, :2] - baseline[:, :2])
    return {
        tag: {name: describe(delta[ix, i]) for i, name in enumerate(("effective", "physical"))}
        for tag, ix in [("all", np.ones(len(z), bool)), *((str(k), z == k) for k in np.unique(z))]
    }


def geometry(items, frames, graphs):
    singles = []
    pairs = []
    rotations = []
    for r, g in zip(items, graphs, strict=True):
        poses = r["poses"]
        m = g["z"].numpy() != 1
        recipe = axes_for(g)
        for i in poses:
            x = np.asarray(frames[i]["x"])
            axis, mask = axes.basis(torch.from_numpy(x), recipe)
            singles.append(
                (
                    x,
                    axis[..., [0, 2], :].numpy() * mask[:, :2, None].numpy(),
                    np.asarray(frames[i]["target_D"]),
                )
            )
            require(i == len(singles) - 1, "Pose mapping")
        if len(poses) == 2:
            i, j = poses
            op, _ = rotation(singles[i][0], singles[j][0], m)
            pairs.append(poses)
            rotations.append(op)
    return singles, np.asarray(pairs), np.asarray(rotations)


def scores(table, items, geoms):
    single, pairs, rots = geoms
    start = 0
    errors = []
    for r in items:
        n = len(r["z"])
        y = table[start : start + n]
        start += n
        for i in r["poses"]:
            x, d, target = single[i]
            site = np.einsum("iab,ia->b", d, y[:, 2:4])
            effective, physical = y[:, :2].T @ x
            errors.append(np.stack([effective, physical, physical + site]) * DEBYE - target)
    e = np.array(errors)
    a, b = pairs.T
    diff = np.einsum("njk,nkl->njl", e[b], rots) - e[a]
    return e, diff


def summary(err, old):
    result = {}
    for j, name in enumerate(METHODS):
        a = np.linalg.norm(err[:, j], axis=1)
        b = np.linalg.norm(old[:, j], axis=1)
        result[name] = dict(
            error_D=describe(a),
            drift_D=describe(np.linalg.norm(err[:, j] - old[:, j], axis=1)),
            better=int((a < b - 1e-10).sum()),
            worse=int((a > b + 1e-10).sum()),
            increased_01=int((a - b > 0.1).sum()),
            increased_05=int((a - b > 0.5).sum()),
            worst_increase_D=float((a - b).max()),
        )
    return result


def aggregate(items, geoms, err, ref):
    a, b = geoms[1].T
    first = [r["poses"][0] for r in items]
    net = np.array([r["net"] for r in items])
    rare = np.array([not set(r["z"]) <= {1, 6, 7, 8} for r in items])
    primary = np.asarray(first)
    nd = {j: i for i, j in enumerate(first)}
    pair_net = net[[nd[j] for j in a]]
    result = dict(
        first=summary(err[0][first], ref[0][first]),
        second=summary(err[0][b], ref[0][b]),
        paired_first=summary(err[0][a], ref[0][a]),
        response=summary(err[1], ref[1]),
    )
    for k in (-1, 0, 1):
        result[f"response_{k}"] = summary(err[1][pair_net == k], ref[1][pair_net == k])
    for k, mask in (("HCNO", ~rare), ("other", rare), *((str(n), net == n) for n in (-1, 0, 1))):
        ids = primary[mask]
        result[f"first_{k}"] = summary(err[0][ids], ref[0][ids])
    return result


@torch.inference_mode()
def run(a):
    root = a.root
    items, frames = study(root)
    test = [graph(r["z"], r["graph"]) for r in items]
    geometry_data = geometry(items, frames, test)
    count = sum(len(g["z"]) for g in test)
    pool = test + list(act.graphs(root, False))
    elements = np.concatenate([g["z"].numpy() for g in pool])
    full = act.model(a.run)
    plans = prune.load(root, a.receipt) if a.receipt else {}
    records = root / "records"
    groups = prune.TRIALS if a.receipt else {"full": prune.TRIALS["full"]}
    result = {}
    for name, shape in groups.items():
        dest = records / f"tables-{name}.npy"
        net = full if name == "full" else prune.resize(full, plans, *shape)
        n = sum(v.numel() for v in net.parameters())
        begin = time.perf_counter()
        values = forward(net, pool, a.cap)
        dt = time.perf_counter() - begin
        if dest.exists():
            np.testing.assert_allclose(
                np.load(dest, allow_pickle=False), values, atol=1.0e-9, rtol=0
            )
        else:
            np.save(dest, values, allow_pickle=False)
        gap = check(values, pool)
        y = scores(values[:count], items, geometry_data)
        if name == "full":
            expected = np.array([[p["old"][k][1] for k in METHODS] for p in frames])
            np.testing.assert_allclose(np.linalg.norm(y[0], axis=-1), expected, atol=1e-9, rtol=0.0)
            ref = y
            baseline = values
        details = aggregate(items, geometry_data, y, ref)
        result[name] = dict(
            params=n,
            trial=shape,
            tables=digest(dest),
            seconds=dt,
            charge_check=gap,
            check=charges(values[count:], baseline[count:], elements[count:]),
            test=charges(values[:count], baseline[:count], elements[:count]),
            metrics=details,
        )
        print(
            name,
            n,
            round(dt, 2),
            {
                k: round(details[k]["r1_full"]["error_D"]["mean"], 4)
                for k in ("first", "second", "response", "response_-1")
            },
            round(details["first"]["r1_full"]["drift_D"]["p95"], 4),
            flush=True,
        )
    dst = "measured" if a.receipt else "baseline"
    print(
        save(
            records / (dst + ".json"),
            dict(
                source=digest(__file__),
                panel=PANEL,
                plan=a.receipt,
                calibration=act.INPUT,
                cap=a.cap,
                threads=torch.get_num_threads(),
                elements=Counter(int(z) for z in elements[:count]),
                results=result,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--receipt")
    p.add_argument("--cap", type=int, default=2048)
    run(p.parse_args())
