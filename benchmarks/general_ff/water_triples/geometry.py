"""Preassigned nearest-neighbor triplets. No force, pressure or energy is used as a target."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

from field_response import common as c
from field_response.common import require
from recorded_sources import sources_for

PLAN = "185fb036cb608af7c633dab7c41ea6f9ad81f67ac19a28fe6e2c5927bb5f105f"
SOURCE = "c51d0ab0633a1921165a3998028ccdc36301f8904e06e36139ef579802e403dd"
AUDIT = "232c3dc3f902c761e570435a94933f472328d50f40ce9ef873ce95e68ba56ae4"
TEMPLATE = "07fb30c4627595be85f5208a33b45accf56394caa1e29e9ff986b5dcca05eea3"
SEEDS = (137, 1137, 2137)
STEPS = tuple(range(36864, 65537, 4096))
N = 729


def nearby(x, central, box):
    require(
        x.ndim == 3
        and x.shape[1:] == (3, 3)
        and np.isfinite(x).all()
        and 0 <= central < len(x)
        and np.isfinite(box)
        and box > 0,
        "Wrong frame",
    )
    oxygen = np.ascontiguousarray(x[:, 0], dtype=float)
    cell = mp.Box.cube(box)
    origin = oxygen[central : central + 1]
    distance = cell.pairwise_distances(origin, oxygen)[0]
    order = np.argsort(distance, kind="stable")[:3]
    require(
        len(order) == 3 and order[0] == central and distance[order[1]] > 1.0,
        "Duplicated oxygen",
    )
    shifts = cell.pairwise_delta(origin, oxygen[order])[0]
    local, _ = mp.op.center_points(x[order], np.array([1.0, 0.0, 0.0]))
    xyz = local + shifts[:, None, :]
    np.testing.assert_allclose(xyz - xyz[:, :1], x[order] - x[order, :1], atol=1e-11, rtol=0)
    return order.tolist(), xyz


def select(x, box, seed, i):
    require(
        x.shape == (N, 3, 3) and seed in SEEDS and i in range(len(STEPS)),
        "Unregistered sampling",
    )
    seen = set()
    for j in range(2):
        for change in range(N):
            central = (seed + 173 * i + 359 * j + change) % N
            ids, xyz = nearby(x, central, box)
            key = tuple(sorted(ids))
            if key not in seen:
                seen.add(key)
                yield ids, xyz, change
                break
        else:
            raise ValueError("Could not obtain two distinct trimers")


def signature(code=c.digest):
    reader = Path(__file__).resolve().parents[1] / "liquid_check/audit.py"
    return dict(
        plan=PLAN, source=SOURCE, reader=code(reader), water=TEMPLATE, code=code(__file__)
    )


def run(root, archive, parent):
    from liquid_check import audit, system

    require(
        c.digest(root / "evidence/spec.md") == PLAN and c.digest(audit.__file__) == AUDIT,
        "Unverified dump reader or design",
    )
    meta = c.read(archive / "evidence/matched.json", SOURCE)
    reference = c.read(parent / "inputs/P/request.json", TEMPLATE)
    x0 = np.asarray(reference["templates"][0]["copies"][0])
    free = mp.Box(mp.core.Cell.undefined())
    shape = free.pairwise_distances(x0, x0)
    length = reference["box_A"]
    require(
        length == system.BOX
        and meta["seeds"] == list(SEEDS)
        and meta["end_inclusive"] == 65536
        and meta["start_exclusive"] == 32768,
        "Different box",
    )
    records = []
    snapshots = {}
    maximum = 0.0
    for seed in SEEDS:
        path = archive / f"trial/matched/{seed}-36"
        old = meta["metadata"][f"mutual-{seed}"]
        s = c.read(path / "status.json", old["status"])
        dump = path / "frames.dump"
        require(
            s["index"] == meta["source"]
            and s["case"] == str(seed)
            and s["mesh"] == 36
            and old["snapshots"] == 17
            and old["samples"] == 1025
            and c.digest(dump) == s["outputs"]["frames.dump"],
            "Wrong native trajectory",
        )
        snapshots[str(seed)] = dict(
            status=old["status"], coordinates=s["outputs"]["frames.dump"]
        )
        for step, obs in audit.trajectory(dump, length, 65536, False):
            if step not in STEPS:
                continue
            np.testing.assert_array_equal(
                obs[:, :, 1], np.repeat(np.arange(1, N + 1)[:, None], 3, axis=1)
            )
            np.testing.assert_array_equal(obs[:, :, 2], np.tile([1, 2, 2], (N, 1)))
            x = obs[:, :, 4:7]
            errors = abs(free.pairwise_distances(x, x) - shape)
            maximum = max(maximum, float(errors.max()))
            require(maximum < 1e-7, "Rigid monomer changed")
            for j, (ids, xyz, changes) in enumerate(select(x, length, seed, STEPS.index(step))):
                y = xyz.reshape(9, 3)
                low, high = free.pair_distance_bounds(y)
                require(low > 0.45 and high < 22, "Outside gas22 domain")
                records.append(
                    dict(
                        number=len(records),
                        key=f"{seed}-{step}-{j}",
                        seed=seed,
                        step=step,
                        slot=j,
                        ids=ids,
                        xyz=xyz.tolist(),
                        adjustments=changes,
                    )
                )
    require(len(records) == len({r["key"] for r in records}) == 48, "Wrong sample size")
    print(len(records), maximum, sum(r["adjustments"] for r in records))
    print(
        c.save(
            root / "records/geometry.json",
            dict(signature=signature(), samples=records, snapshots=snapshots, rigid=maximum),
        )
    )


def load(root, stamp):
    require(
        len(stamp) == 64 and c.digest(root / "evidence/spec.md") == PLAN,
        "Missing sample commitment",
    )
    doc = c.read(root / "records/geometry.json", stamp)
    keys = [f"{seed}-{step}-{j}" for seed in SEEDS for step in STEPS for j in range(2)]
    rows = doc["samples"]
    require(
        doc["signature"] == signature(sources_for(root / "records/geometry.json"))
        and doc["rigid"] < 1e-7
        and [r["key"] for r in rows] == keys
        and [r["number"] for r in rows] == list(range(48)),
        "Changed sampling order or inputs",
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "parent"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
