"""Check translation geometry, units and reference consistency without fitting or prediction."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

from long_range.records import ACCEPTANCE, SOURCE
from nonbonded.identity import digest, read, save

DATA = "bfd1ee1273bf781921d4061d6ddb10cebe1a4343af4e045a8bec51145cfcf259"
PROTOCOL = "d986da50dddc8c4b9a689bf5a8dcc690c8b95abdb1f54a5210abdc6ab6e040dc"


def inventory(root):
    folder = root / "records"
    ref = read(folder / "data.json", DATA)
    if (
        digest(root / "evidence/acceptance.md") != ACCEPTANCE
        or digest(root / "evidence/audit.md") != PROTOCOL
        or ref["protocol"] != ACCEPTANCE
        or ref["source"] != SOURCE
        or digest(folder / "data.npz") != ref["arrays"]
    ):
        raise ValueError("Different dataset")
    with np.load(folder / "data.npz", allow_pickle=False) as f:
        a = dict(f)
    return ref["records"], a


def portions(row, arrays):
    i, n = row["start"], row["frames"]
    j, m = row["atom_start"], row["atoms"]
    k = row["offset"]
    return (
        arrays["z"][j : j + m],
        arrays["coords"][k : k + n * m].reshape(n, m, 3),
        slice(i, i + n),
    )


def boundaries(distance):
    d = distance
    return {
        "all": np.ones(len(distance), bool),
        "main": (d >= 2) & (d < 6),
        "short": d < 2,
        "contact": (d >= 2) & (d < 3),
        "near": (d >= 3) & (d < 4),
        "middle": (d >= 4) & (d < 6),
        "long": d >= 6,
    }


def derivative(t, y):
    # At missing interior points use the actual offsets. No interpolation.
    u = np.lib.stride_tricks.sliding_window_view(t, 5) - t[2:-2, None]
    a = u[:, None, :] ** np.arange(5)[None, :, None]
    v = np.broadcast_to(np.array([0.0, 1.0, 0.0, 0.0, 0.0])[None, :, None], (len(a), 5, 1))
    w = np.linalg.solve(a, v)[..., 0]
    return -(w * np.lib.stride_tricks.sliding_window_view(y - y[-1], 5)).sum(1)


def lengths(x):
    x = np.asarray(x, dtype=float)
    return mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, x)


def measure(root):
    records, fields = inventory(root)
    geom = {}
    checks = {}
    drop = Counter()
    hist = Counter()
    values = {}
    for row in records:
        z, x, s = portions(row, fields)
        n = row["n"]
        for cid, side in ((row["a"], slice(n)), (row["b"], slice(n, None))):
            atoms = z[side]
            xyz = x[0, side]
            xyz, _ = mp.op.center_points(xyz)
            d = lengths(xyz)
            if cid not in geom:
                geom[cid] = dict(z=atoms.tolist(), x=xyz.tolist(), uid=cid)
                checks[cid] = dict(records=0, internal=0.0, cartesian=0.0)
            if geom[cid]["z"] != atoms.tolist():
                raise ValueError(("Changed element order", cid))
            q = checks[cid]
            old = np.asarray(geom[cid]["x"])
            q["internal"] = max(q["internal"], float(np.max(abs(d - lengths(old)))))
            q["cartesian"] = max(q["cartesian"], float(np.max(abs(xyz - old))))
            q["records"] += 1
        r = fields["gap"][s]
        order = fields["order"][s]
        np.testing.assert_allclose(r, 0.2 + order * 0.1, atol=1e-8, rtol=0)
        if not np.all(np.diff(order) > 0) or order[-1] != 99:
            raise ValueError("Unexpected frame")
        drop.update(map(int, np.setdiff1d(np.arange(100), order)))
        hist[(row["group"], row["a"] == row["b"])] += 1
        e = fields["energy"][s]
        f = fields["force"][s]
        net = fields["net"][s]
        fd = derivative(r, e)
        axis = f[2:-2, 0]
        error = axis - fd
        for name, ok in boundaries(fields["distance"][s]).items():
            mid = ok[2:-2]
            if mid.sum() == 0:
                continue
            scores = values.setdefault(name, [])
            scores.append(
                (
                    int(mid.sum()),
                    float(np.linalg.norm(net[2:-2][mid], axis=1).mean()),
                    float(abs(error[mid]).mean()),
                    float(error[mid].mean()),
                    float(abs(axis[mid] + fd[mid]).mean()),
                    float(abs(error[mid] - f[-1, 0]).mean()),
                    float(abs(fd[mid]).mean()),
                    float(abs(axis[mid]).mean()),
                )
            )
    if len(geom) != 100 or not all(item["records"] == 101 for item in checks.values()):
        raise ValueError("Unequal monomer counts")
    stats = {}
    names = (
        "net_norm",
        "abs_difference",
        "bias",
        "opposite_sign",
        "shift_last",
        "slope",
        "axis_force",
    )
    for name, rows in values.items():
        data = np.asarray(rows)
        stats[name] = dict(
            pairs=len(rows),
            middle_frames=int(data[:, 0].sum()),
            pair_means=dict(zip(names, data[:, 1:].mean(0).tolist(), strict=True)),
            quantiles=np.quantile(
                data[:, 1:], [0, 0.05, 0.5, 0.95, 0.99, 1.0], axis=0
            ).tolist(),
        )
    status = stats["main"]["pair_means"]
    passed = status["net_norm"] <= 0.01 and status["abs_difference"] <= 0.01
    summary = dict(
        data=DATA,
        protocol=PROTOCOL,
        missing=drop,
        populations={str(k): v for k, v in hist.items()},
        worst_internal=max(r["internal"] for r in checks.values()),
        worst_cartesian=max(r["cartesian"] for r in checks.values()),
        checks=checks,
        inputs=geom,
        statistics=stats,
        force_qualified=passed,
        code=digest(Path(__file__)),
    )
    print(summary["populations"], drop, summary["worst_internal"], summary["worst_cartesian"])
    print("force", status, passed)
    print(save(root / "records/quality.json", summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    measure(p.parse_args().root)
