"""Replay unaltered ByteFF-26 parameters in a separate, nonperiodic native engine."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from native_scans import table
from native_shef import SERIAL
from native_short_range import frames
from native_switches import run_engine
from native_tables.frames import isolated
from nonbonded.identity import digest, read, save

SOURCE = "5126cb2e0d7790e00d9bf29d4edfbf10cb107f2ca187d53e78548675a7fa38f9"
MASS = {
    1: 1.008,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    9: 18.998403,
    15: 30.973762,
    35: 79.904,
    53: 126.90447,
}
FILES = ("system.in", "system.data", "poses.dump")


def build(root, row, tables, x):
    n = row["n"]
    z = row["z"]
    box = np.array([[-30.0, 30.0]] * 3)
    r = np.linalg.norm(x[:, :n, None] - x[:, None, n:], axis=-1)
    if r.min() <= 0.45 or r.max() >= 14 or len(x) != 10:
        raise ValueError("Invalid geometry")
    left, right = (tables[row[k]]["params"] for k in ("left", "right"))
    q, s, e = (left[k] + right[k] for k in ("q", "sigma", "epsilon"))
    if len(q) != len(z) or len(s) != len(z) or len(e) != len(z) or min(s) <= 0 or min(e) < 0:
        raise ValueError("Invalid external table")
    data = isolated(
        x[0],
        1 + (np.arange(len(z)) >= n),
        np.arange(1, len(z) + 1),
        q,
        [MASS[v] for v in z],
        30.0,
    )
    (root / "system.data").write_text(data)
    (root / "poses.dump").write_text(table.dump(x, box))
    coeff = "\n".join(
        f"pair_coeff {i} {i} {v:.17g} {w:.17g}"
        for i, (v, w) in enumerate(zip(e, s, strict=True), 1)
    )
    (root / "system.in").write_text(f"""units real
boundary f f f
atom_style full
read_data system.data
pair_style lj/cut/coul/cut 14
{coeff}
pair_modify mix arithmetic shift no
neighbor 2.0 bin
neigh_modify exclude molecule/intra all every 1 delay 0 check yes
fix evaluate all nve
thermo 1
thermo_style custom step pe ecoul evdwl emol ke etotal
thermo_modify norm no lost error format float %.17g
dump audit all custom 1 frames.dump id x y z fx fy fz
dump_modify audit sort id format float %.17g
rerun poses.dump dump x y z box no
unfix evaluate
""")


def replay(root, row, source, binary):
    work = root / row["key"]
    src = work / "input"
    dst = work / "engine"
    src.mkdir(parents=True)
    dst.mkdir()
    ref = source["records"][row["key"]]
    if ref["identity"] != row["identity"] or ref["role"] != row["role"]:
        raise ValueError("Identity")
    truth = np.asarray(ref["values"])
    x = np.array([p["x"] for p in row["poses"]])
    build(src, row, source["tables"], x)
    text = run_engine(src, dst, FILES, binary, "")
    obs, f, t = frames(dst / "frames.dump", text, len(row["z"]), 9, False)
    np.testing.assert_allclose(obs, x, rtol=0, atol=1.0e-10)
    energy = float(abs(t[:, 1] - truth[:, 0]).max())
    force = float(abs(f[:, row["n"] :].sum(1) - truth[:, 1:]).max())
    net = float(abs(f.sum(1)).max())
    if not (energy < 1.0e-5 and force < 1.0e-5 and net < 1.0e-8):
        raise ValueError((row["key"], energy, force, net))
    return dict(
        energy=energy,
        force=force,
        net=net,
        files={f: digest(dst / f) for f in (*FILES, "log.lammps", "frames.dump")},
    )


def run(root, base, path, binary, phase, trial=None):
    if digest(binary) != SERIAL or digest(root / "evidence/spec.md") != table.SPEC:
        raise ValueError("Incompatible protocol")
    book = read(base / "records/design.json", table.DESIGN)
    source = read(root / "records/ff26.json", SOURCE)
    if source["design"] != table.DESIGN or source["spec"] != table.SPEC:
        raise ValueError("Wrong official parameters")
    code = digest(Path(__file__))
    if phase == "development":
        old = read(root / "evidence/ff-pilot.json", trial)
        if (
            not trial
            or old["program"] != code
            or old["source"] != SOURCE
            or len(old["records"]) != 4
        ):
            raise ValueError("Missing trial")
    rows = [
        r
        for r in book["records"]
        if r["role"] in {"fit", "dev"} and (phase == "development" or r["pilot"])
    ]
    if len(rows) != (48 if phase == "development" else 4):
        raise ValueError("Unexpected group")
    path.mkdir()
    details = {}
    for row in rows:
        v = details[row["key"]] = replay(path, row, source, binary)
        if (
            phase == "development"
            and row["pilot"]
            and v["files"]["frames.dump"] != old["records"][row["key"]]["files"]["frames.dump"]
        ):
            raise ValueError("Different complete replay")
        print(row["key"], v["energy"], v["force"], flush=True)
    largest = {k: max(v[k] for v in details.values()) for k in ("energy", "force", "net")}
    print(largest)
    print(
        save(
            root / "evidence" / ("ff-" + phase + ".json"),
            dict(
                program=code,
                engine=SERIAL,
                source=SOURCE,
                records=details,
                maximum=largest,
                trial=trial,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "path", "binary"):
        p.add_argument(k, type=Path)
    p.add_argument("phase", choices=("pilot", "development"))
    p.add_argument("--trial")
    run(**vars(p.parse_args()))
