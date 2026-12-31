"""Additional locked predictions on the same geometries. This module never opens a QM file."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import axes
from deformation_check import forecast
from field_response.common import require
from nonbonded.identity import digest, read, save
from predict import axes_for
from reference import DEBYE
from verify_permanent import single_esp

PARENT = "d2c8a237bacabe12033f5dea8f5e5145453a46004ed2c54ce872006c794ce42c"
SURFACES = ("1.6", "2.0")


@dataclass(frozen=True)
class Sample:
    records: list
    cases: list
    static: dict
    points: dict
    methods: list


def load(root):
    meta = read(root / "records/lock.json", PARENT)
    desc = forecast.panel(root)
    path = root / "predictions"
    records = read(path / "records.json", meta["predictions"])["rows"]
    frozen = {}
    for key, d in (("grids", "points"), ("static", "static")):
        name = path / (d + ".npz")
        require(digest(name) == meta[key], "Changed numerical baseline")
        with np.load(name, allow_pickle=False) as f:
            frozen[d] = dict(f)
    require(
        len(desc) * 2 == len(records) and meta["methods"] == list(forecast.METHODS), "Panel size"
    )
    return Sample(records, desc, frozen["static"], frozen["points"], meta["methods"])


def evaluate(row, table, recipe, grids, delta):
    x = torch.as_tensor(row["x"], dtype=torch.double)
    z = torch.as_tensor(row["z"])
    y = torch.as_tensor(table, dtype=torch.double)
    q = y[:, 1]
    mu, theta = axes.moments(y[:, 2:7], *axes.basis(x, recipe))
    if delta is not None:
        require(delta.shape == x.shape and np.isfinite(delta).all(), "Wrong moment response")
        mu = mu + torch.from_numpy(delta)
    require(
        abs(q.sum() - row["net"]) < 1.0e-9
        and abs(z - y[:, 7:12].sum(1) - q).max() < 1.0e-8
        and (y[:, 12:17] > 0).all(),
        "Invalid multipoles or shells",
    )
    v = (q @ x + mu.sum(0)).numpy() * DEBYE
    p = {}
    for key in SURFACES:
        grid = torch.from_numpy(grids[row["uid"] + "_base_" + key])
        p[key] = single_esp(x, grid, z, y[:, 7:12], y[:, 12:17], mu, theta).numpy()
    return v, p


@torch.inference_mode()
def write(sample, graphs, tables, corrections, dest, source):
    methods = list(tables)
    require(
        methods[0] == "prior" and not set(methods[1:]).intersection(sample.methods),
        "Unexpected control",
    )
    count = len(sample.records)
    p0 = sample.methods.index("prior")
    moments = np.empty((count, len(methods), 3))
    surf = {k: [] for k in SURFACES}
    start = 0
    worst = 0.0
    for idx, (case, graph) in enumerate(zip(sample.cases, graphs, strict=True)):
        n = len(case["z"])
        require(graph["z"].tolist() == case["z"], "Wrong map")
        sl = slice(start, start + n)
        r = axes_for(graph)
        extra = corrections(idx, sl)
        for j in range(2):
            index = 2 * idx + j
            row = sample.records[index]
            require(
                row["parent"] == case["uid"] and row["x"] == case[("x", "alternate")[j]],
                "Pose changed",
            )
            results = []
            for k, name in enumerate(methods):
                delta = extra[name][j] if name in extra else None
                v, p = evaluate(row, tables[name][sl], r, sample.points, delta)
                moments[index, k] = v
                results.append(p)
            worst = max(
                worst, float(abs(moments[index, 0] - np.array(row["dipoles"][p0]) * DEBYE).max())
            )
            for key in SURFACES:
                values = np.column_stack([p[key] for p in results])
                surf[key].append(values)
                worst = max(worst, float(abs(values[:, 0] - row["potentials"][key][p0]).max()))
        start += n
    require(
        worst < 1.0e-9 and all(len(v) == start for v in tables.values()),
        "Changed prior or row count",
    )
    data = {"moments_D": moments}
    for key, chunks in surf.items():
        data[key] = np.concatenate(chunks)
        data["index" + key] = np.cumsum([0, *map(len, chunks)])
    require(all(np.isfinite(v).all() for v in data.values()), "Nonfinite predictions")
    p = dest / "predictions.npz"
    require(not p.exists(), "Already sealed")
    np.savez(p, **data)
    return save(
        p.with_suffix(".json"),
        dict(
            code=digest(__file__),
            parent=PARENT,
            source=source,
            methods=methods,
            arrays=digest(p),
            control_gap=worst,
            frames=count,
        ),
    )
