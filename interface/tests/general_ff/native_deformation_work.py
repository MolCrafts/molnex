"""Native serial LAMMPS verification of the seven graph-derived response terms."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import native_deformation_switch as mode
import native_nitrogen_work as parent
from deformation import response
from deformation_native import codec, validation
from field_response import common as c
from native_rank.validation import peak
from permanent_export import coordinates
from three_axis import export

STEP = 1.0e-5


def get(root, rank, arm):
    folder = root / f"rank{rank}" / ("all" if arm == "off" else arm)
    top, data, extra, _ = codec.read(folder)
    request = c.read(root / "poses.json")
    index, xyz = coordinates.bind(top, request)
    keys = [r["graph"] for r in index]
    rows = [data["tables"][k] for k in keys]
    updates = [extra[k] if arm != "off" else None for k in keys]
    files = codec.render(folder, request, on=arm != "off")
    expected = root / f"rank{rank}" / ("deck_" + arm)
    c.require(
        all((expected / k).read_text() == v for k, v in files.items()), "Different deck after read"
    )
    return rows, updates, xyz, files, top


def permutation(rows):
    order = []
    for row in rows:
        n = len(row["z"])
        indices = np.arange(n) + len(order)
        adj = [[] for _ in range(n)]
        for i, j in row["bonds"]:
            adj[i].append(j)
            adj[j].append(i)
        for neighbors in adj:
            h = [a for a in neighbors if row["z"][a] == 1]
            if len(h) > 1:
                indices[h] = indices[h[::-1]]
        order.extend(indices.tolist())
    c.require(sorted(order) == list(range(len(order))) and order != sorted(order), "No H swap")
    return np.array(order)


def frames(rows, xyz, small):
    x = np.concatenate(xyz)
    rng = np.random.default_rng(129)
    start = x + rng.normal(0, 0.025, x.shape)
    move = np.array([0.8, -0.6, 0.3])
    op = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    c.require(np.linalg.det(op) > 0, "Not a proper rotation")
    center = start.mean(0)
    shift = permutation(rows)
    angles = np.linspace(-0.03, 0.03, 13)
    distort = rng.normal(size=x.shape)
    poses = [
        start,
        start + move,
        (start - center) @ op + center + move,
        -(start - center) @ op + center + move,
        start[shift],
        x,
        *[x + s * distort for s in angles],
    ]
    if not small:
        for d in parent.directions(start):
            poses.extend([start + STEP * d, start - STEP * d])
    return np.asarray(poses), op, shift, 6 + len(angles)


def virial(x, f):
    rel = x - x.mean(1, keepdims=True)
    m = np.einsum("fna,fnb->fab", rel, f)
    return np.stack([0.5 * (m[:, a, b] + m[:, b, a]) for a, b in parent.work.COMPONENTS], axis=1)


def compare(rows, params, measured, op, shift, n):
    x, f, t, w = measured
    rel = x - x.mean(1, keepdims=True)
    checks = dict(
        net=peak(f.sum(1)),
        torque=peak(np.cross(rel, f).sum(1)),
        reported=peak(w - virial(x, f)),
        translation=peak(f[0] - f[1]),
        rotation=peak(f[0] @ op - f[2]),
        mirror=peak(f[0] @ op + f[3]),
        exchange=peak(f[0, shift] - f[4]),
        invariant=peak(t[0, 1] - t[1:5, 1]),
    )
    points = [0, 1, 2, 3, 4, 5, 6, n // 2, n - 1]
    energies, forces = zip(
        *(validation.derivatives(rows, params, x[k]) for k in points), strict=True
    )
    checks["energy"] = peak(t[points, 1] - np.asarray(energies))
    checks["force"] = peak(f[points] - np.array(forces))
    checks["strain"] = peak(w[points] - virial(x[points], np.asarray(forces)))
    if n < len(x):
        d = -(t[n::2, 1] - t[n + 1 :: 2, 1]) / (2 * STEP)
        checks["finite_force"] = peak(f[0].ravel() - d[:-6])
        checks["finite_strain"] = peak(w[0] - d[-6:])
    return checks


def alternate(params, kind, groups):
    rng = np.random.default_rng(129)
    items = []
    j = codec.CHANNELS.index(kind)
    for t, v in zip(params, groups, strict=True):
        values = np.zeros_like(t.sites)
        # Site scores are equal on equivalent groups, also in synthetic controls.
        values[:, j] = (
            rng.standard_normal(len(v))[v.ravel()] * [0.15, 0.06, 0.06, 0.25, 0.65, 0.65, 0.035][j]
        )
        items.append(replace(t, sites=values))
    return items


def validate_table(t, x):
    if t is None:
        return 0.0
    delta = response.corrections(t, x)
    other = torch.stack([validation.delta(t, torch.from_numpy(v)) for v in x])
    return peak(delta - other.numpy())


def run(a):
    exe, book = mode.verified(a.build, a.example)
    a.dest.mkdir(parents=True)
    records = {}
    for rank in (2,) if a.small else (1, 2):
        base = None
        options = (
            ("off", "all")
            if a.small
            else ("off", "local", "all", *(codec.CHANNELS if rank == 2 else ()))
        )
        for label in options:
            arm = label if label in ("off", "all", "local") else "all"
            rows, params, xyz, files, top = get(a.example, rank, arm)
            if arm != label:
                indices, _ = coordinates.bind(top, c.read(a.example / "poses.json"))
                groups = [top.templates[t["graph"]].graph["equivalent"].numpy() for t in indices]
                params = alternate(params, label, groups)
                files = codec.inject(export.native(top, rows, xyz, "graph"), rows, params)
            poses, op, shift, n = frames(rows, xyz, a.small)
            sub = a.dest / f"r{rank}_{label}"
            actual, proof = parent.native(exe, sub, files, poses)
            checks = compare(rows, params, actual, op, shift, n)
            groups = np.split(poses[:n], np.cumsum(list(map(len, xyz)))[:-1], axis=1)
            checks["dipoles"] = max(
                validate_table(t, x) for t, x in zip(params, groups, strict=True)
            )
            if label == "off":
                base = actual
                if a.old:
                    prev, _ = parent.native(a.old, a.dest / f"r{rank}_old", files, poses)
                    checks["disabled"] = max(peak(l - r) for l, r in zip(actual, prev, strict=True))
            effect = peak(actual[2][:n, 1] - base[2][:n, 1])
            print(rank, label, "effect", effect, checks, flush=True)
            tolerance = dict(
                energy=1e-7,
                force=1e-6,
                strain=1e-5,
                reported=1e-5,
                finite_force=1e-5,
                finite_strain=1e-5,
                disabled=1e-12,
                dipoles=1e-11,
            )
            c.require(all(v < tolerance.get(k, 1e-6) for k, v in checks.items()), "Work mismatch")
            c.require(label == "off" or effect > 1e-8, "No measurable response")
            records[f"r{rank}_{label}"] = dict(
                frames=len(poses), errors=checks, effect=effect, proof=proof
            )
    meta = dict(
        program=c.digest(__file__),
        verification=c.digest(validation.__file__),
        engine=mode.BINARY,
        examples=mode.EXAMPLES,
        step=STEP,
        records=records,
        small=a.small,
        old=c.digest(a.old) if a.old else None,
    )
    print(c.save(a.dest / "work.json", meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "example", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--old", type=Path)
    p.add_argument("--small", action="store_true")
    run(p.parse_args())
