"""Numerical audit of LAMMPS' typed C–X–P contribution, never performing integration."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from angle_native import morse
from native_scans.table import dump
from native_shef import SERIAL
from native_short_range import frames
from native_switches import run_engine
from native_tables.frames import isolated
from nonbonded.identity import digest, save

SPACING = 1.0e-5
ANGLES = (60, 90, 105, 130, 155, 180)


def data():
    return isolated(
        [[-2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        [1, 1, 2],
        [1, 2, 3],
        [0.0, 0.0, 0.0],
        [12.011, 79.904, 30.973762],
        24.0,
        bonds=[(0, 1)],
    )


def config(angle, d):
    t = np.deg2rad(angle)
    return np.array([[-2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-d * np.cos(t), d * np.sin(t), 0.0]])


def dataset():
    labels = []
    poses = []
    base = np.eye(9).reshape(9, 3, 3) * SPACING
    for angle in ANGLES:
        for d in (2.5, 3.3, 5.0):
            labels.append((angle, d, False))
            poses.append(config(angle, d))
    for angle in [180, 130]:
        c = np.cos(np.deg2rad(angle))
        d = 2.0 * c + np.sqrt(21.0 + 4.0 * c * c)
        a = config(angle, d)
        assert abs(np.linalg.norm(a[2] - a[0]) - 5.0) < 1.0e-13
        labels.append((angle, float(d), True))
        poses.append(a)
    q = np.asarray(poses)
    x = np.concatenate((q[:, None], q[:, None] + base, q[:, None] - base), axis=1).reshape(
        -1, 3, 3
    )
    return labels, x


def script(region):
    s, t = morse.commands((1, 2, 3), region=region)
    return f"""units real
boundary f f f
atom_style full
bond_style zero
read_data system.data
bond_coeff *
pair_style hybrid/overlay lj/cut 17 {s}
pair_coeff * * lj/cut 0 1
{t}
special_bonds lj/coul 0 0 0
neighbor 2 bin
neigh_modify every 1 delay 0 check yes
fix evaluate all nve
thermo 1
thermo_style custom step pe ecoul evdwl emol ke etotal
thermo_modify norm no lost error format float %.17g
dump audit all custom 1 frames.dump id x y z fx fy fz
dump_modify audit sort id format float %.17g
rerun poses.dump dump x y z box no
unfix evaluate
"""


def maximum(a):
    return float(np.max(np.abs(a)))


def run(path, engine, region):
    labels, x = dataset()
    source = path / "input"
    out = path / "output"
    source.mkdir(parents=True)
    out.mkdir()
    files = {
        "system.in": script(region),
        "system.data": data(),
        "poses.dump": dump(x, np.array([[-24.0, 24.0]] * 3)),
    }
    for k, v in files.items():
        (source / k).write_text(v)
    text = run_engine(source, out, list(files), engine, "")
    y, g, table = frames(out / "frames.dump", text, 3, len(x) - 1, False)
    np.testing.assert_allclose(y, x, rtol=0, atol=2.0e-13)
    e = table[:, 1].reshape(-1, 19)
    numerical = ((e[:, 10:] - e[:, 1:10]) / (2.0 * SPACING)).reshape(-1, 3, 3)
    v, f, p = morse.evaluate(x, region=region)
    reference = g[::19]
    discrepancy = g - f
    torque = np.cross(x, g).sum(1)
    results = []
    for i, (a, r, matched) in enumerate(labels):
        results.append(
            dict(
                angle=a,
                r=r,
                matched=matched,
                energy=float(e[i, 0]),
                force=maximum(discrepancy[i * 19]),
                numerical=maximum(reference[i] - numerical[i]),
                predicted=maximum(p[i * 19]),
            )
        )
    stats = dict(
        frames=len(x),
        coords=maximum(y - x),
        energy=maximum(v - table[:, 1]),
        force=maximum(discrepancy),
        residual=maximum(discrepancy - p),
        numerical=maximum(reference - numerical),
        formula_numerical=maximum(f[::19] - numerical),
        net=maximum(g.sum(1)),
        torque=maximum(torque),
    )
    print(region, stats, results[-2:], flush=True)
    return dict(
        region=region,
        summary=stats,
        details=results,
        log=digest(out / "log.lammps"),
        dump=digest(out / "frames.dump"),
        files={k: digest(source / k) for k in files},
    )


def check(root, engine, path):
    if digest(engine) != SERIAL or digest(root / "evidence/spec.md") != morse.SPEC:
        raise ValueError("Changed engine or specification")
    path.mkdir()
    result = {}
    for label, region in (("flat", morse.REGION), ("transition", (4.0, 6.0))):
        result[label] = run(path / label, engine, region)
    for label, row in result.items():
        stats = row["summary"]
        if (
            max(
                stats[k]
                for k in ("energy", "coords", "residual", "formula_numerical", "net", "torque")
            )
            >= 1.0e-6
        ):
            raise ValueError(label)
        row["consistent"] = max(stats["force"], stats["numerical"]) < 1.0e-6
    if not result["flat"]["consistent"]:
        raise ValueError("Inconsistent inside flat region")
    print(
        save(
            path / "check.json",
            dict(
                results=result,
                spec=morse.SPEC,
                program=digest(Path(__file__)),
                terms=digest(Path(morse.__file__)),
                binary=SERIAL,
                spacing=SPACING,
                values=morse.DEFAULT,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "engine", "path"):
        p.add_argument(k, type=Path)
    check(**vars(p.parse_args()))
