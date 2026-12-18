"""Recompute fixed THREE_C2 tables in native LAMMPS, checking all atom and strain derivatives."""

from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

import native_nitrogen_work as parent
from field_response import common as c
from native_rank import reference as ref
from native_rank.validation import bodies, peak
from permanent_export import tables
from recorded_sources import sources_for
from three_axis import export, fixtures, moments, overlay

BUILD = "03704dde4f921f28703e17d9384add402ebe8574b330b9d72b74d52e026d7d67"
BINARY = "0ef57e6acb6967b2b308a2ff399aef5405b97b93eba1f952e17c26d3a479d75d"
TABLES = "d5b29aa861eb76b2dc32020a55b0c7d8091029c67c06a3386d092f16f511184e"
STEP = 1.0e-5


def engine(path):
    receipt = c.read(path / "build.json", BUILD)
    exe = path / "lmp"
    c.require(
        c.digest(exe) == receipt["binary"] == BINARY
        and receipt["source"] == c.digest(overlay.__file__)
        and receipt["spec"] == moments.SPEC
        and receipt["header"] == c.digest(overlay.HEADER)
        and all(c.digest(path / "overlay" / k) == v for k, v in receipt["overlay"].items()),
        "Different THREE build",
    )
    return exe


def load(root, rank):
    spec = c.read(root / "record.json", TABLES)
    top, params, stamp = tables.read(root / f"rank{rank}")
    c.require(
        spec["program"] == c.digest(fixtures.__file__)
        and spec["tables"][str(rank)] == stamp
        and spec["moment"] == c.digest(moments.__file__)
        and spec["export"] == sources_for(root / "record.json")(export.__file__)
        and top.rank == rank,
        "Different synthetic fixtures",
    )
    return top, params, stamp


def physical(d, xyz):
    x, _, _, q, i, j, _, alpha, k = ref.inputs(d, xyz)
    c.require(alpha is None and len(x) == 1, "Single point required")
    fields = []
    start = 0
    for row in d["source"]:
        end = start + len(row["z"])
        fields.append(moments.lab(row, x[0, start:end]))
        start = end
    mu, theta = (torch.cat(v).unsqueeze(0) for v in zip(*fields, strict=True))
    energy = k * ref.permanent(x, q, mu, theta / 3.0, i, j)
    force = -torch.autograd.grad(energy.sum(), x)[0]
    return energy.detach().numpy(), force.detach().numpy()


def model(top, params, names, x):
    rows = [params["tables"][top.refs[name]] for name in names]
    return dict(
        source=rows,
        initial=x,
        molecules={str(i): r for i, r in enumerate(rows)},
        settings=top.flags,
        profile="gas22",
    )


def orders(name, n):
    for triple in permutations((1, 2, 3)):
        order = [0, *triple]
        if name == "NMe3":
            for i in triple:
                order += list(range(4 + (i - 1) * 3, 4 + i * 3))
        order += list(range(len(order), n))
        yield order


def probes(names):
    poses = []
    centers = {}
    symmetry = []
    trace = []

    def sample(h, skew=False):
        return np.concatenate(fixtures.pair(names, h, skew))

    for key, h, skew in (
        ("flat", 0.0, False),
        ("bent", 0.2, False),
        ("boundary", 1.0 / 3, False),
        ("saturated", 0.4, False),
        ("skew", 0.13, True),
    ):
        state = sample(h, skew)
        centers[key] = len(poses)
        poses.append(state)
        v = parent.directions(state)
        poses.extend(state + STEP * np.stack((v, -v), axis=1).reshape(-1, *state.shape))
    direction = np.random.default_rng(122137)
    rotation = np.linalg.qr(direction.normal(size=(3, 3)))[0]
    for key in ("flat", "skew"):
        state = poses[centers[key]]
        for j, order in enumerate(orders(names[0], len(state))):
            for sign in (1.0, -1.0):
                q = (rotation if j or sign < 0 else np.eye(3)) * sign
                symmetry.append((centers[key], len(poses), order, q))
                poses.append(state[order] @ q + [0.38, -0.24, 0.13])
    for direction in ("vertical", "lateral"):
        for h in (-1.0e-4, -1.0e-7, 0.0, 1.0e-7, 1.0e-4):
            state = sample(h if direction == "vertical" else 0.0)
            if direction == "lateral":
                state[2, 0] += h
            trace.append(len(poses))
            poses.append(state)
    return np.asarray(poses), centers, symmetry, trace


def verify(d, output, centers, symmetry, trace):
    x, f, t, w = output
    rel = x - x.mean(1, keepdims=True)
    product = np.einsum("kni,knj->kij", rel, f)
    sym = np.stack(
        [0.5 * (product[:, a, b] + product[:, b, a]) for a, b in parent.work.COMPONENTS], axis=1
    )
    errors = dict(total=peak(f.sum(1)), torque=peak(np.cross(rel, f).sum(1)), virial=peak(w - sym))
    errors["covariance_force"] = max(peak(f[k, ids] @ rot - f[i]) for k, i, ids, rot in symmetry)
    errors["covariance_energy"] = max(peak(t[k, 1] - t[i, 1]) for k, i, _, _ in symmetry)
    checks = [*centers.values(), *trace, *[r[1] for r in symmetry]]
    exact = [physical(d, x[[i]]) for i in checks]
    errors["energy"] = peak(np.concatenate([v[0] for v in exact]) - t[checks, 1])
    errors["force"] = peak(np.concatenate([v[1] for v in exact]) - f[checks])
    for key, i in centers.items():
        n = x[i].size + 6
        e = t[i + 1 : i + 1 + 2 * n, 1]
        diff = -(e[::2] - e[1::2]) / (2.0 * STEP)
        errors[key + "_atoms"] = peak(diff[:-6] - f[i].ravel())
        errors[key + "_strain"] = peak(diff[-6:] - w[i])
    continuity = {}
    for k, idx in (("vertical", trace[:5]), ("lateral", trace[5:])):
        for name, arr in (("energy", t[:, 1]), ("force", f), ("virial", w)):
            # The two offsets differ by a factor of 1000. Test the one-sided
            # limits, including components insensitive to the displacement.
            large = max(peak(arr[i] - arr[idx[2]]) for i in (idx[0], idx[4]))
            small = max(peak(arr[i] - arr[idx[2]]) for i in (idx[1], idx[3]))
            c.require(small <= 0.002 * large + 1.0e-9, ("Discontinuous", k, name, large, small))
            continuity[k + "_" + name] = [large, small]
    c.require(
        all(v < (1.0e-5 if "energy" in k else 1.0e-4) for k, v in errors.items()),
        ("Work mismatch", errors),
    )
    return errors, continuity


def stock(a, out, top, params, names, d, xyz, measured):
    positions = fixtures.pair(names, 0.0)
    files = export.native(top, d["source"], positions, "stock")
    out.mkdir()
    stamps = parent.check.write(out / "input", files)
    text, proof = parent.check.runner.engine_case(a.stock, out / "input", out / "output", stamps, 1)
    x, f, t = parent.check.reader.frames(out / "output/frames.dump", text, len(xyz), 0, True)
    np.testing.assert_allclose(x[0], xyz, atol=1.0e-12, rtol=0)
    force, torque = bodies(d, x, f - measured[1][[0]])
    terms = dict(energy=peak(t[0, 1] - measured[2][0, 1]), force=peak(force), torque=peak(torque))
    c.require(max(terms.values()) < 1.0e-5, ("Stock projection", terms))
    return dict(errors=terms, files=stamps, proof=proof, individual=peak(f - measured[1][[0]]))


def run(a):
    torch.set_num_threads(1)
    exe = engine(a.build)
    c.require(c.digest(a.stock) == parent.check.audit.BINARY, "Wrong stock control")
    a.dest.mkdir()
    records = {}
    for rank in (1, 2):
        top, params, token = load(a.tables, rank)
        for names in fixtures.SUITE[:1] if a.small else fixtures.SUITE:
            poses, centers, symmetry, trace = probes(names)
            d = model(top, params, names, poses[0])
            key = "-".join(names) + f"-r{rank}"
            files = export.native(top, d["source"], fixtures.pair(names, 0.0), "graph")
            # The unordered orientation and all amplitudes stay in the engine.
            for h, skew in ((0.4, False), (0.13, True), (-0.4, False)):
                deck = export.native(top, d["source"], fixtures.pair(names, h, skew), "graph")
                c.require(deck["system.prm"] == files["system.prm"], "Table depends on pose")
            result, proof = parent.native(exe, a.dest / key, files, poses)
            errors, jump = verify(d, result, centers, symmetry, trace)
            control = stock(a, a.dest / (key + "-stock"), top, params, names, d, poses[0], result)
            records[key] = dict(
                **proof,
                errors=errors,
                continuity=jump,
                frames=len(poses),
                stock=control,
                parameters=token,
            )
            print(key, len(poses), max(errors.values()), control["individual"], flush=True)
    maximum = {k: max(r["errors"][k] for r in records.values()) for k in errors}
    print(maximum)
    print(
        c.save(
            a.dest / "record.json",
            dict(
                program=c.digest(__file__),
                source=TABLES,
                build=BUILD,
                step=STEP,
                small=a.small,
                records=records,
                maximum=maximum,
                frames=sum(r["frames"] for r in records.values()),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "stock", "tables", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--small", action="store_true")
    run(p.parse_args())
