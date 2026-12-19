"""Check molecular virials, constraint geometry, DOF and native trajectory integrity."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

from liquid_check import system as s
from native_tables import frames
from nonbonded.identity import digest, read, save

THERMO = (
    "Step Temp KinEng PotEng TotEng Press Volume c_pbare c_preal c_plr "
    "E_vdwl E_coul E_long E_mol v_pcom c_sumterm[1] c_sumterm[2]"
).split()
FIRST = "081a078c165ccaccf4cb474bb5cbb4aa9a90b388d1d1620f298c48ff60d6a37b"


def close(x, y, tol=1e-7):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0.0, equal_nan=False)


def parse(path, steps, box):
    lines = path.read_text().splitlines()
    (i,) = [i for i, t in enumerate(lines) if t.split() == THERMO]
    (j,) = [j for j, t in enumerate(lines) if t.startswith("Loop time of ")]
    if (
        i >= j
        or "Dangerous builds = 0" not in lines
        or not any("729 rigid bodies with 2187 atoms" in t for t in lines)
    ):
        raise ValueError("Incomplete thermo results")
    a = np.array([row.split() for row in lines[i + 1 : j]], dtype=np.float64)
    if not np.isfinite(a).all() or a.shape[1] != len(THERMO):
        raise ValueError("Nonfinite thermo output")
    close(a[:, 0], np.arange(0, steps + 1, 1 if steps == 1 else 64), 0.0)
    close(a[:, 6], box**3)
    close(a[:, 3], a[:, 10:13].sum(1))
    close(a[:, 13], 0.0)
    close(a[:, 4], a[:, 2] + a[:, 3])
    close(a[:, 7], a[:, 8] + a[:, 9])
    close(a[:, 2], a[:, 1] * (s.DOF * s.KB / 2))
    close(a[:, 14], a[:, 7] + (a[:, 15] * s.MVV2E - a[:, 16]) * s.NKTV2P / (3 * a[:, 6]))
    return a


def snapshot(frame, box, step, oxygen=False):
    fields = (
        ("id",) + frames.UNWRAPPED
        if oxygen
        else frames.IDENTITY + frames.UNWRAPPED + frames.VELOCITY + frames.FORCE
    )
    n = s.N if oxygen else 3 * s.N
    expected = 1 + np.arange(n) * (3 if oxygen else 1)
    # This campaign records 17 significant digits for the cell lengths.
    if frame.box is None:
        raise ValueError("Missing cell")
    close(frame.box.origin, np.zeros(3), 1e-11)
    close(frame.box.matrix, np.eye(3) * box, 1e-11)
    table = frames.dump_rows(frame, fields, n, step=step, pbc=[True] * 3, ids=expected)
    return table[:, 1:] if oxygen else table.reshape(s.N, 3, -1)


def trajectory(path, box, steps, oxygen):
    stride = 1 if steps == 1 else (256 if oxygen else 4096)
    grid = range(0, steps + 1, stride)
    with mp.io.lammps.LammpsDumpReader(path) as reader:
        if len(reader) != len(grid):
            raise ValueError("Wrong number of water snapshots")
        for step, current in zip(grid, reader, strict=True):
            yield step, snapshot(current, box, step, oxygen)


def frame(a, base, t, q):
    close(a[:, :, 1], np.tile(np.arange(1, s.N + 1)[:, None], (1, 3)), 0.0)
    close(a[:, :, 2], np.tile([1, 2, 2], (s.N, 1)), 0.0)
    close(a[:, :, 3], np.tile(q, (s.N, 1)), 1e-13)
    close(a[:, :, 3].sum(), 0.0, 1e-9)
    x, v, f = (a[:, :, j : j + 3] for j in (4, 7, 10))

    def differences(b):
        return b - np.roll(b, 1, axis=1)

    dx = differences(x)
    dist = mp.op.vector_lengths(dx)
    err = np.max(np.abs(dist - mp.op.vector_lengths(differences(base))))
    radial = np.max(np.abs((dx * differences(v)).sum(-1)))
    cell = mp.Box.cube(t[6] ** (1 / 3))
    lengths = cell.bond_lengths(x, [(0, 2), (1, 0), (2, 1)])
    split = not np.allclose(lengths, dist, rtol=0.0, atol=1.0e-10)
    if err > 1.0e-7 or radial > 1.0e-7 or split:
        raise ValueError(("Nonrigid or broken images", err, radial))
    u = s.center(v)
    kinetic = s.MASS.sum() * (u * u).sum()
    virial = ((x - s.center(x)) * f).sum()
    press = t[7] + (kinetic * s.MVV2E - virial) * s.NKTV2P / (3 * t[6])
    close((v**2 * s.MASS).sum() * s.MVV2E / 2, t[2], 1.0e-6)
    close(kinetic, t[15])
    close(virial, t[16], 1.0e-6)
    close(press, t[14], 1.0e-5)
    return dict(
        rigid_A=float(err),
        radial=float(radial),
        speed_com_A_fs=float(np.linalg.norm(u.mean(0))),
        max_force=float(np.linalg.norm(f, axis=-1).max()),
        net_force=float(np.linalg.norm(f.sum((0, 1)))),
        pressure_atm=float(abs(t[14] - press)),
    )


def verify(root, mode, key, c, detail, start):
    folder = root / mode / key
    for k, v in (detail["files"] | c["files"]).items():
        if digest(folder / k) != v:
            raise ValueError((folder, k, "mismatch"))
    box = c["box_A"]
    steps = c["steps"]
    x0 = start["x"]
    initial = x0 + s.center(x0) * (box / 27.936 - 1)
    t = parse(folder / "log.lammps", steps, box)
    rows = {int(row[0]): row for row in t}
    close(t[0, 1], s.T if c["seed"] else 0.0, 1e-9)
    oxy = dict(trajectory(folder / "oxygen.dump", box, steps, True))
    checks = []
    for j, a in trajectory(folder / "frames.dump", box, steps, False):
        close(oxy[j], a[:, 0, 4:7], 1e-9)
        if j == 0:
            close(a[:, :, 4:7], initial, 1e-9)
            close(a[:, :, 7:10], start[str(c["seed"])], 1.0e-12)
            zeroframe = a
        checks.append(frame(a, initial, rows[j], c["q"]))
    maxima = {k: max(q[k] for q in checks) for k in checks[0]}
    maxima.update(
        thermo=len(t),
        snapshots=len(checks),
        oxygen=len(oxy),
        Tend=float(t[-1, 1]),
        Tmax=float(t[:, 1].max()),
    )
    return maxima, t, zeroframe, np.stack(list(oxy.values()))


def pressure(cases):
    lo, mid, hi, real, step = (cases[k][1] for k in ("lo", "mid", "hi", "real", "first"))
    scale = s.NKTV2P / (3 * mid[0, 6])
    a = cases["mid"][2]
    setup = mid[0, 7] - (a[:, :, 4:7] * a[:, :, 10:13]).sum() * scale
    close(setup, mid[0, 5], 1e-7)
    close(real[0, 12], 0.0)
    close(real[0, 3], mid[0, 3] - mid[0, 12])
    close(real[0, 7], mid[0, 8])
    fd = -(hi[0] - lo[0]) * s.NKTV2P / (hi[0, 6] - lo[0, 6])
    result = {}
    for k, exact, measured in (
        ("pair", fd[10] + fd[11], real[0, 14]),
        ("kspace", fd[12], mid[0, 14] - real[0, 14]),
        ("total", fd[3], mid[0, 14]),
        ("integrated", fd[3], step[1, 5]),
    ):
        error = abs(exact - measured)
        tol = max(10.0, 0.005 * abs(exact))
        result[k] = dict(
            difference=float(error),
            limit=float(tol),
            finite=float(exact),
            virial=float(measured),
            passed=bool(error <= tol),
        )
    return dict(
        components=result,
        initial_engine=float(mid[0, 5]),
        setup_estimate=float(setup),
        initial_discrepancy=float(setup - fd[3]),
        passed=all(v["passed"] for v in result.values()),
    )


def preflight(root, results):
    record = read(root / "records/trial.json", results)
    h = s.reference(root, record["decks"])
    old = root / "initial"
    original = read(old / "records/trial.json", FIRST)
    checks = {}
    metrics = {}
    with np.load(root / "records/start.npz", allow_pickle=False) as start:
        for name in s.MODELS:
            cases = {}
            for tag, *_ in s.settings(True):
                key = name + "-" + tag
                cases[tag] = verify(
                    root, "trial", key, h["cases"][key], record["details"][key], start
                )
                metrics[key] = cases[tag][0]
                if tag == "pilot":
                    for file in ("frames.dump", "oxygen.dump"):
                        if (
                            original["details"][key]["files"][file]
                            != record["details"][key]["files"][file]
                        ):
                            raise ValueError("Additional diagnostics changed dynamics")
            checks[name] = pressure(cases)
            print(name, checks[name], metrics[name + "-pilot"])
    passed = all(v["passed"] for v in checks.values())
    print(
        save(
            root / "evidence/check.json",
            dict(
                passed=passed,
                checks=checks,
                metrics=metrics,
                results=results,
                code=digest(Path(__file__)),
                initial=FIRST,
            ),
        )
    )
    if not passed:
        raise ValueError("Rigid pressure check failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("results")
    preflight(**vars(p.parse_args()))
