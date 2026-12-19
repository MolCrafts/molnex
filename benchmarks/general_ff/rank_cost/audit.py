"""Read back native finite differences, trajectories and loop timings."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import molpy as mp
import numpy as np

from liquid_check import system
from native_rank.validation import peak
from nonbonded.identity import digest, read, save
from polar_liquid import cells
from rank_cost import decks


def values(path, row, xyz, charge):
    mode = row["mode"]
    steps = row["steps"]
    text = (path / "log.lammps").read_text()
    (seconds,) = re.findall(
        r"Loop time of (\S+) on 1 procs for " + str(steps) + r" steps with 2187 atoms", text
    )
    loop = float(seconds)
    if (
        not 0.0 < loop < 900
        or "WARNING:" in text
        or "ERROR:" in text
        or not text.startswith("LAMMPS (22 Jul 2025 - Update 4)")
    ):
        raise ValueError("Unexpected engine conditions")
    columns = "Step PotEng KinEng TotEng Temp E_coul E_vdwl E_long"
    high = mode != "r0-S"
    pol = mode.endswith("P")
    if high:
        columns += " c_parts[4] c_parts[5]"
        if (
            "multipole: cut 12 aewald 0.36 bsorder 8 FFT 64 64 64" not in text
            or ("polar: cut 12 aewald 0.37 bsorder 8 FFT 64 64 64" in text) != pol
            or ("include mpole polar bond" in text) != pol
            or "AMOEBA group count: 729" not in text
            or text.count("pair table, perpetual, skip from (1)") != 2
        ):
            raise ValueError(("Bad Ewald settings", mode))
    elif "kspace_style pppm" not in text or "amoeba" in text.lower():
        raise ValueError("Expected the rank zero molecular PPPM form")
    log = mp.io.read_lammps_log(path / "log.lammps")
    (run,) = log.runs
    if run.thermo.columns != columns.split() or log.warnings:
        raise ValueError("Thermo schema")
    t = run.thermo.rows
    expected = np.arange(0, steps + 1, decks.SAVE)
    np.testing.assert_array_equal(t[:, 0], expected)
    np.testing.assert_allclose(t[:, 3], t[:, 1] + t[:, 2], rtol=0, atol=1e-8)
    np.testing.assert_allclose(t[:, 1], t[:, 5:8].sum(1), rtol=0, atol=1e-8)
    if high:
        np.testing.assert_allclose(t[:, 5], t[:, 8:10].sum(1), rtol=0, atol=1e-8)
        if not pol:
            np.testing.assert_array_equal(t[:, 9], 0.0)
        elif np.any(t[:, 9] >= 0):
            raise ValueError("Missing induction")
    if not np.isfinite(t).all():
        raise ValueError("Nonfinite log")
    arrays = []
    keys = "id mol_id type_id charge xu yu zu fx fy fz".split()
    with mp.io.lammps.LammpsDumpReader(path / "frames.dump") as dump:
        for i, frame in zip(expected, dump, strict=True):
            if frame.meta["timestep"] != i or frame["atoms"].keys() != keys:
                raise ValueError("Changed atom schema")
            np.testing.assert_allclose(
                frame.box.matrix, np.eye(3) * system.BOX, rtol=0, atol=1e-10
            )
            x = np.column_stack([frame["atoms"][k] for k in keys])
            np.testing.assert_array_equal(x[:, 0], np.arange(1, 3 * system.N + 1))
            np.testing.assert_array_equal(x[:, 1], np.repeat(np.arange(1, system.N + 1), 3))
            np.testing.assert_array_equal(x[:, 2], np.tile([1, 2, 2], system.N))
            np.testing.assert_allclose(x[:, 3], np.tile(charge, system.N), rtol=0, atol=1.0e-13)
            arrays.append(x[:, 4:].reshape(system.N, 3, 6))
    data = np.array(arrays)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite trajectory")
    x, f = data[..., :3], data[..., 3:]
    start = decks.coordinates(xyz, row["shift"])
    residual = mp.Box.cube(system.BOX).delta(
        start.reshape(-1, 3), x[0].reshape(-1, 3), minimum_image=True
    )
    np.testing.assert_allclose(residual, 0.0, atol=1e-10, rtol=0.0)
    lengths = mp.op.vector_lengths(x - np.roll(x, 1, axis=2))
    rigid = peak(lengths - lengths[0])
    drift = peak(t[:, 3] - t[0, 3]) / system.N
    if rigid >= 1.0e-7 or drift >= 0.002:
        raise ValueError(("Rigidity or drift", rigid, drift))
    a = x[0, 0]
    first = f[0, 0]
    projections = (
        np.stack([first.sum(0), np.cross(mp.op.center_points(a)[0], first).sum(0)]) @ decks.AXIS
    )
    times = {k: float(v) for k, v in re.findall(r"(Mpole|Induce|Polar)\s+time:\s+(\S+)", text)}
    return (
        dict(
            loop=loop,
            projection=projections.tolist(),
            energy=float(t[0, 1]),
            rigid=rigid,
            drift=drift,
            ke=float(t[0, 2]),
            temperature=float(t[0, 4]),
            components=times,
            ms_per_step=1000 * loop / steps if steps else None,
            frames=len(t),
        ),
        x[0],
        f[0],
    )


def pilot(observed):
    checks = {}
    for m in decks.MODES:
        center = observed[m + "-base"]["projection"]
        fd = [
            (observed[m + "-" + k + "lo"]["energy"] - observed[m + "-" + k + "hi"]["energy"])
            / (2 * decks.STEP)
            for k in ("shift", "turn")
        ]
        delta = abs(np.array(center) - fd)
        checks[m] = dict(
            force=float(delta[0]),
            torque=float(delta[1]),
            numerical=fd,
            analytical=center,
            passed=bool(max(delta) < 0.002),
        )
        print(m, delta, flush=True)
    return checks


def timing(observed):
    values = {}
    for m in decks.MODES:
        values[m] = np.array([observed[f"{m}-{s}"]["ms_per_step"] for s in system.SEEDS])

    def stats(x):
        return dict(
            minimum=float(np.min(x)),
            median=float(np.median(x)),
            maximum=float(np.max(x)),
            values=x.tolist(),
        )

    output = {}
    for m, v in values.items():
        output[m] = dict(
            passed=True,
            ms=stats(v),
            relative=stats(v / values["r0-S"]),
            versus_rank_zero=stats(v / values["r0-" + m[-1]]),
            versus_static=stats(v / values[m[:-1] + "S"]),
        )
        print(m, output[m]["ms"], output[m]["versus_static"]["median"])
    return output


def check(a):
    h = read(a.source / "index.json", a.sha)
    obs = read(a.trial / "index.json", a.results)
    if (
        h["spec"] != decks.SPEC
        or h["program"] != digest(Path(decks.__file__))
        or obs["source"] != a.sha
        or obs["spec"] != decks.SPEC
        or obs["engine"] != cells.BINARY
        or obs["molpy"] != "0.20.1"
    ):
        raise ValueError("Reproduction mismatch")
    kind = obs["stage"]
    start = decks.inputs(a.geometry)
    records = {}
    charges = None
    first = {}
    kin = {}
    for row, (m, key, seed) in zip(h["stages"][kind], decks.series(kind), strict=True):
        name = m + "-" + str(seed or key)
        case = obs["records"][name]
        folder = a.trial / name
        if (
            name != row["tag"]
            or not case["passed"]
            or any(digest(folder / k) != v for k, v in row["files"].items())
            or digest(folder / "log.lammps") != case["log"]
            or digest(folder / "frames.dump") != case["dump"]
        ):
            raise ValueError(name)
        src = a.source / "base" / m
        meta = read(src / "inference.json", row["source"])
        deck = read(src / "deck.json", meta["deck"])
        params = read(src / "parameters.json", deck["parameters"])
        q = params["templates"]["water"]["q"]
        charges = q if charges is None else charges
        if q != charges:
            raise ValueError("Charge changed")
        report, x, f = values(folder, row, start, charges)
        records[name] = report
        if seed is not None:
            if abs(report["temperature"] - system.T) > 1.0e-4:
                raise ValueError(("Unexpected initial temperature", report["temperature"]))
            a = mp.io.read_lammps_data(
                folder / "system.data", atom_style="full" if m == "r0-S" else "amoeba"
            )["atoms"]
            v = np.column_stack([a[k] for k in ("id", "vx", "vy", "vz")])
            if not np.array_equal(kin.setdefault(seed, v), v):
                raise ValueError("Different initial velocities")
            old = first.setdefault(m, (x, f))
            for u, t in zip(old, (x, f), strict=True):
                np.testing.assert_allclose(u, t, atol=1.0e-8, rtol=0.0)
    if set(records) != set(obs["records"]):
        raise ValueError("Unexpected trials")
    checks = pilot(records) if kind == "pilot" else timing(records)
    passed = all(v["passed"] for v in checks.values())
    print(
        save(
            a.root / "evidence" / (a.out + ".json"),
            dict(
                source=a.sha,
                results=a.results,
                spec=decks.SPEC,
                stage=kind,
                program=digest(Path(__file__)),
                records=records,
                checked=checks,
                passed=passed,
            ),
        )
    )
    if not passed:
        raise ValueError("Outside agreed tolerances")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "geometry", "source", "trial"):
        p.add_argument(k, type=Path)
    for k in ("sha", "results", "out"):
        p.add_argument(k)
    check(p.parse_args())
