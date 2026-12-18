"""Check frozen static moments against the native engine without retaining trajectory files."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

import native_recovered as engines
import native_three_work as test
from axis_balance import assess, panel, static
from field_response.common import digest, require, save
from permanent_export import topology
from three_axis import export, fixtures, forecast


def pair(name, h, skew=False):
    if name in fixtures.TEMPLATES:
        return fixtures.pair((name, "H2O"), h, skew)
    # Match the prescribed bond length, preserve the exact permutation of the ligand rows.
    x, y = fixtures.pair(("PF3", "H2O"), h, skew)
    return x * (panel.SPECIES[name][2] / forecast.MOLECULES["PF3"][2]), y


def probes(name):
    if name in fixtures.TEMPLATES:
        return test.probes((name, "H2O"))
    poses = []
    centers = {}
    symmetry = []
    trace = []
    for key, h, skew in (
        ("flat", 0, False),
        ("bent", 0.2, False),
        ("boundary", 1 / 3, False),
        ("saturated", 0.4, False),
        ("skew", 0.13, True),
    ):
        state = np.concatenate(pair(name, h, skew))
        centers[key] = len(poses)
        poses.append(state)
        v = test.parent.directions(state)
        poses.extend(state + test.STEP * np.stack((v, -v), axis=1).reshape(-1, *state.shape))
    rng = np.random.default_rng(142)
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    for k in ("flat", "skew"):
        pos = poses[centers[k]]
        for order in test.orders(name, len(pos)):
            for matrix in (rotation, -rotation):
                symmetry.append((centers[k], len(poses), order, matrix))
                poses.append(pos[order] @ matrix + [0.19, -0.31, 0.25])
    for lateral in (False, True):
        for u in (-1.0e-4, -1.0e-7, 0, 1.0e-7, 1.0e-4):
            state = np.concatenate(pair(name, 0 if lateral else u))
            if lateral:
                state[2, 0] += u
            trace.append(len(poses))
            poses.append(state)
    return np.asarray(poses), centers, symmetry, trace


def validate(a):
    require(digest(a.lmp) == engines.EXTENDED, "Unverified binary")
    graphs, selected = assess.frozen(a.root)
    old, parameters, token = test.load(a.tables, 2)
    control = {k: parameters["tables"][ref] for k, ref in old.refs.items()}
    for name in ("NMe3", "H2O", "MeNH2", "BH3"):
        require(static.correct(control[name], selected) is control[name], "Ordinary site changed")
    request = fixtures.request(2, ("H2O", "NMe3"))
    request["templates"].update({k: forecast.smiles(*v[:2]) for k, v in panel.SPECIES.items()})
    top = topology.decode(request)
    params = dict(
        tables={
            ref: static.correct(graphs[k], selected) if k in graphs else control[k]
            for k, ref in top.refs.items()
        }
    )
    checks = {}
    for name in (*panel.SPECIES, "NMe3"):
        names = (name, "H2O")
        poses, centers, symmetry, trace = probes(name)
        d = test.model(top, params, names, poses[0])
        n = len(d["source"][0]["z"])
        xyz = pair(name, 0.0)
        deck = export.native(top, d["source"], xyz, "graph")
        for h, skew in ((0.4, False), (-0.4, False), (0.13, True)):
            pos = pair(name, h, skew)
            export.bind(top, fixtures.geometry(top, names, pos))
            check = export.native(top, d["source"], pos, "graph")
            require(deck["system.prm"] == check["system.prm"], "Geometry-dependent parameters")
        require(n + 3 == poses.shape[1], "Unexpected atom count")
        with tempfile.TemporaryDirectory(prefix="axis-balance-") as folder:
            result, _ = test.parent.native(a.lmp, Path(folder, name), deck, poses)
            errors, jump = test.verify(d, result, centers, symmetry, trace)
        checks[name] = dict(
            frames=len(poses),
            cartesian=(3 * n + 9) * len(centers),
            strain=6 * len(centers),
            permutations=len(symmetry),
            maximum=max(errors.values()),
            energy=errors["energy"],
            force=errors["force"],
            virial=errors["virial"],
            work_atoms=max(v for k, v in errors.items() if k.endswith("_atoms")),
            work_strain=max(v for k, v in errors.items() if k.endswith("_strain")),
            continuity=max(t[-1] for t in jump.values()),
        )
        print(name, len(poses), max(errors.values()), flush=True)
    print(
        save(
            a.root / "records/native.json",
            dict(
                engine=engines.EXTENDED,
                program=digest(__file__),
                validation=digest(test.__file__),
                source=token,
                lock=digest(a.root / "records/lock.json"),
                unchanged=["NMe3", "H2O", "MeNH2", "BH3"],
                checks=checks,
                frames=sum(r["frames"] for r in checks.values()),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "tables", "lmp"):
        p.add_argument(k, type=Path)
    validate(p.parse_args())
