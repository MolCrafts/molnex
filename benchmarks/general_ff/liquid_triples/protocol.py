"""Two rigid-liquid ensembles, same nearest-neighbour rule, frozen graph tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

from field_response import common as c
from field_response.common import require
from recorded_sources import sources_for
from water_triples import geometry as g
from water_triples import registry as r

SPEC = "eaa969494bd4d73544cd59ae3c2d67e7c9d23e84a6f75e02428c1b1eee96b936"
MODELS = "f6d4d16864e0bf7ebf5a1120d7d76d103410a098a3c9e64db1f33ec22b24bbcc"
PARENT = "893e7facf9da6bcc11b35cda4a59d0a28d949866f530e5098141aa9a1d922e51"
ARMS = ("B", "Q", "O", "H", "C", "U", "T")
SOURCES = ("S", "P")
PROBES = tuple(range(0, 96, 16))


def shape(x):
    points = np.asarray(x, dtype=float)
    require(points.ndim >= 2 and points.shape[-1] == 3, "Expected Cartesian coordinates")
    n = points.shape[-2]
    batch = points.reshape(-1, n, 3)
    distances = mp.Box(mp.core.Cell.undefined()).pairwise_distances(batch, batch)
    return distances.reshape(*points.shape[:-2], n, n)


def fingerprint(xyz):
    r = shape(np.array(xyz).reshape(9, 3))[np.triu_indices(9, 1)]
    require(r.min() > 0.45 and r.max() < 22, "Geometry outside valid static gas range")
    return tuple(np.sort(r).round(7))


def verify(root):
    require(
        c.digest(root / "evidence/spec.md") == SPEC and c.digest(g.__file__) == r.GEOMCODE,
        "Frozen contract or selection modified",
    )


def expected():
    return [
        (source, seed, step, j)
        for source in SOURCES
        for seed in g.SEEDS
        for step in g.STEPS
        for j in range(2)
    ]


def ordered(rows):
    require(
        len(rows) == 96
        and len(set(r["key"] for r in rows)) == 96
        and len({fingerprint(v["xyz"]) for v in rows}) == 96,
        "Missing or duplicated sample",
    )
    for i, (row, meta) in enumerate(zip(rows, expected(), strict=True)):
        source, seed, step, j = meta
        require(
            row["number"] == i
            and (row["source"], row["seed"], row["step"], row["slot"]) == meta
            and row["key"] == f"{source}-{seed}-{step}-{j}",
            "Unregistered row",
        )
    return rows


def load(root, digest):
    verify(root)
    packet = c.read(root / "records/geometry.json", digest)
    require(
        packet["selector"] == sources_for(root / "records/geometry.json")(__file__)
        and packet["original"] == r.GEOMETRY
        and packet["parent"] == PARENT
        and packet["tables"] == MODELS,
        "Changed sample",
    )
    return ordered(packet["rows"])


def run(root, prior, parent, work, models):
    from liquid_check import audit, system

    verify(root)
    archive = c.read(parent / "records/results.json", PARENT)
    previous = c.read(prior / "records/geometry.json", r.GEOMETRY)
    signed = c.read(models / "records/table.json", MODELS)
    require(
        c.digest(audit.__file__) == g.AUDIT and set(signed["templates"]) == set(ARMS),
        "Changed readers or labels",
    )
    reference = shape(np.array(signed["origin"]))
    seen = {fingerprint(row["xyz"]) for row in previous["samples"]}
    rows = []
    traces = {}
    maxerror = 0.0
    for mode in SOURCES:
        for seed in g.SEEDS:
            group = f"{mode}-{seed}"
            item = archive["record"][group]
            name = ("S36" if mode == "S" else "P36-6") + f"-np8-{seed}"
            path = work / "main/production" / name
            status = c.read(path / "status.json", item["status"])
            file = path / "frames.dump"
            require(
                status["trial"]["name"] == name
                and status["exit"] == 0
                and status["pass_native"]
                and item["stable"]
                and item["snapshots"] == 17
                and c.digest(file) == status["outputs"]["frames.dump"],
                "Changed native trajectory",
            )
            traces[group] = dict(
                status=item["status"], trajectory=status["outputs"]["frames.dump"]
            )
            for step, obs in audit.trajectory(file, system.BOX, 65536, False):
                if step not in g.STEPS:
                    continue
                np.testing.assert_array_equal(
                    obs[:, :, 1], np.repeat(np.arange(1, g.N + 1)[:, None], 3, axis=1)
                )
                np.testing.assert_array_equal(obs[:, :, 2], np.tile([1, 2, 2], (g.N, 1)))
                x = obs[:, :, 4:7]
                maxerror = max(maxerror, float(np.max(abs(shape(x) - reference))))
                require(maxerror < 1e-7, "Changed water template")
                for j, (ids, xyz, changes) in enumerate(
                    g.select(x, system.BOX, seed, g.STEPS.index(step))
                ):
                    geometry = fingerprint(xyz)
                    require(geometry not in seen, "Duplicate earlier geometry")
                    seen.add(geometry)
                    rows.append(
                        dict(
                            number=len(rows),
                            source=mode,
                            seed=seed,
                            step=step,
                            slot=j,
                            key=f"{group}-{step}-{j}",
                            ids=ids,
                            xyz=xyz.tolist(),
                            adjustments=changes,
                        )
                    )
    ordered(rows)
    print(len(rows), maxerror, sum(row["adjustments"] for row in rows))
    print(
        c.save(
            root / "records/geometry.json",
            dict(
                rows=rows,
                traces=traces,
                selector=c.digest(__file__),
                spec=SPEC,
                original=r.GEOMETRY,
                parent=PARENT,
                tables=MODELS,
                max_error=maxerror,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "prior", "parent", "work", "models"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
