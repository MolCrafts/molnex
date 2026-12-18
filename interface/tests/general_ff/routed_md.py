"""Replay effective-charge examples with LAMMPS and MolPy.

Pass a trusted example directory. Only the four static engine files are copied into
each temporary LAMMPS working directory. This checker never loads weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import molpy as mp

from native_tables import frames

N = 39
FILES = ("system.data", "system.in.init", "system.in.settings", "system.in")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def potential(text, dielectric):
    frame = frames.numbered(text.encode(), N)
    atoms = frames.sites(frame).tolist()
    topology = mp.Topology(N)
    bonds = frame["bonds"]
    topology.add_bonds(list(zip(bonds["atomi"].tolist(), bonds["atomj"].tolist(), strict=True)))
    hops = [topology.distances(i) for i in range(N)]
    terms = []
    forces = [[0.0] * 3 for _ in range(N)]
    for i, a in enumerate(atoms):
        for j, b in enumerate(atoms[:i]):
            n = hops[i][j]
            if 0 <= n < 3:
                continue
            weight = 1 / 1.2 if n == 3 else 1
            r = math.dist(a[4:], b[4:])
            e = 332.06371 / dielectric * weight * a[3] * b[3] / r
            terms.append(e)
            for d in range(3):
                f = e * (a[4 + d] - b[4 + d]) / (r * r)
                forces[i][d] += f
                forces[j][d] -= f
    return math.fsum(terms), forces


def trajectory(path):
    fields = ("id",) + frames.POSITION + frames.FORCE
    with mp.io.lammps.LammpsDumpReader(path) as dump:
        return [
            frames.dump_rows(f, fields, N, step=i).tolist()
            for i, f in zip(range(6), dump, strict=True)
        ]


def replay(src, engine, lib):
    book = src / "manifest.json"
    if book.exists():
        files = json.loads(book.read_text())["files"]
        if any(digest(src / k) != files[k] for k in FILES):
            raise ValueError("Changed MD input")
    script = (src / "system.in").read_text()
    dielectric = float(
        next(x.split()[1] for x in script.splitlines() if x.startswith("dielectric "))
    )
    scaled = next(
        line.split()
        for line in (src / "system.in.settings").read_text().splitlines()
        if line.startswith("special_bonds ")
    )
    if list(map(float, scaled[-3:])) != [0, 0, 1 / 1.2]:
        raise ValueError("Wrong fixture 1-4 convention")
    expected, forces = potential((src / "system.data").read_text(), dielectric)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in FILES:
            shutil.copyfile(src / name, work / name)
        env = dict(HOME=tmp, PATH="/usr/bin:/bin", OMP_NUM_THREADS="1")
        if lib:
            env["LD_LIBRARY_PATH"] = lib
        call = subprocess.run(
            [engine, "-in", "system.in", "-screen", "none"],
            env=env,
            cwd=work,
            capture_output=True,
            text=True,
            timeout=240,
        )
        path = work / "log.lammps"
        text = path.read_text() if path.exists() else ""
        if call.returncode or "ERROR:" in text:
            raise ValueError((text + call.stderr)[-750:])
        active = False
        samples = {}
        for line in text.splitlines():
            cols = line.split()
            if cols and cols[0] == "Step" and cols[1] == "PotEng" and cols[-1] == "E_coul":
                active = True
            elif active:
                if cols and len(cols) == 8 and cols[0].isdigit():
                    samples[int(cols[0])] = list(map(float, cols[1:]))
                else:
                    active = False
        if sorted(samples) != list(range(6)) or not all(
            math.isfinite(v) for r in samples.values() for v in r
        ):
            raise ValueError("Missing thermo samples")
        traj = trajectory(work / "trajectory.dump")
    error = abs(samples[0][-1] - expected)
    if error > 1e-8:
        raise ValueError(f"Analytic Coulomb energy error {error}")
    return (
        dict(
            version=text.splitlines()[0],
            initial=samples[0][0],
            final=samples[5][0],
            data=digest(src / "system.data"),
            coulomb=samples[0][-1],
            abs_energy_error=error,
            frames=len(traj),
        ),
        samples[0],
        forces,
        traj,
    )


def maxdiff(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def run(root, lmp, lib):
    report, base, forces, traj = replay(root / "original", lmp, lib)
    results = {"original": report}
    for arm in ("b7s", "b7e"):
        results[arm] = {}
        reference = None
        for key in ("full", "shards", "saved"):
            entry, initial, f, seq = replay(root / arm / key, lmp, lib)
            delta = max(
                abs(seq[0][i][j + 4] - traj[0][i][j + 4] - f[i][j] + forces[i][j])
                for i in range(N)
                for j in range(3)
            )
            other = maxdiff(initial[1:-1], base[1:-1])
            state = [x for step in seq for row in step for x in row]
            if reference is None:
                reference = state
            difference = maxdiff(state, reference)
            if delta > 1e-8 or other > 1e-10 or difference > 1e-8:
                raise ValueError((arm, key, delta, other, difference))
            entry.update(
                max_force_delta_error=delta,
                max_nonelectrostatic_error=other,
                max_trajectory_difference=difference,
            )
            results[arm][key] = entry
    return dict(engine=digest(lmp), results=results, files=list(FILES), runs=7)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("examples", "engine", "record"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--library-path")
    args = cli.parse_args()
    data = run(args.examples, args.engine.resolve(), args.library_path)
    args.record.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["runs"], data["results"]["b7e"]["shards"])
