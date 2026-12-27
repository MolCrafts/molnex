"""Paired NVT runs for the 60A development and confirmation boxes. No network in loop."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from field_response.common import digest, read, require, save
from liquid_check import audit, structure
from liquid_check import system as w
from liquid_response import calibration, radial
from rank_solver import basis
from rank_water import audit as checked
from rank_water import series

PARENT = "2b8ee26e27de1c9437954b2f607b9567fed942243723e95fc9cd02125706e3fb"
CALIBRATION = "c6a9e25f8bb9b52e7cf14c21d0d43a35c29cfb6c7244b0c09fc5f08034a949e3"
MODES = {"S": "S36", "P": "P36-6"}
STEPS = (0, 64, 8192, 16384, 32768, 65536)


def source(a):
    c = read(a.root / "records/projection.json", CALIBRATION)
    require(
        c["basis"] == digest(radial.__file__)
        and c["program"] == digest(calibration.__file__)
        and c["inner"] == radial.TAIL.inner
        and c["outer"] == radial.TAIL.outer
        and digest(a.engine) == PARENT,
        "Changed fit or engine",
    )
    return c["models"][a.mode]


def run(a, folder, dest, x, scale, strength, n, seed):
    box = w.BOX * scale
    start = x + (scale - 1) * w.center(x)
    data = series.coordinates((folder / "system.data").read_text(), start, box)
    v = w.rigid_velocity(start, seed) if seed else np.zeros_like(x)
    if seed:
        data = (
            data.rstrip()
            + "\n\nVelocities\n\n"
            + "".join(
                f"{i} {u:.17g} {s:.17g} {z:.17g}\n"
                for i, (u, s, z) in enumerate(v.reshape(-1, 3), 1)
            )
        )
    script = (folder / "rigid.in").read_text()
    if n in (0, 64):
        script = series.schedule(script, n)
    else:
        require(n in STEPS and script.endswith("run 65536\n"), "Unknown run length")
        script = script.removesuffix("run 65536\n") + f"run {n}\n"
    files = {
        "system.data": data,
        "system.in": script,
        "system.table": radial.TAIL.table(folder, strength),
        "system.prm": (folder / "system.prm").read_text(),
        "system.key": basis.solver((folder / "system.key").read_text(), MODES[a.mode]),
    }
    dest.mkdir(parents=True)
    for name, text in files.items():
        (dest / name).write_text(text)
    cmd = [
        str(a.mpi),
        "-launcher",
        "fork",
        "-bind-to",
        "none",
        "-n",
        str(a.ranks),
        str(a.engine),
        "-in",
        "system.in",
        "-screen",
        "none",
    ]
    env = {
        "LD_LIBRARY_PATH": os.environ["LD_LIBRARY_PATH"],
        "PATH": f"{a.mpi.parent}:/usr/bin:/bin",
        "HOME": str(dest),
        "OMP_NUM_THREADS": "1",
    }
    start_time = time.monotonic()
    with (dest / "stdout").open("w") as out, (dest / "stderr").open("w") as err:
        p = subprocess.run(cmd, cwd=dest, env=env, stdout=out, stderr=err, timeout=3600 + n)
    require(
        p.returncode == 0
        and not (dest / "stderr").read_text().strip()
        and not (dest / "stdout").read_text().strip(),
        "Native run failed at " + str(dest),
    )
    case = dict(steps=n, seed=seed, grid=36, ranks=a.ranks, mode=a.mode)
    t, duration = checked.thermo(dest, case, box)
    full = checked.trajectory(dest / "frames.dump", box, n, False)
    oxy = checked.trajectory(dest / "oxygen.dump", box, n, True)
    audit.close(full[0][:, :, 4:7], start, 1e-9)
    audit.close(full[0][:, :, 7:10], v, 1e-9)
    charge = read(folder / "parameters.json")["templates"]["water"]["q"]
    checks = []
    for step, frame in full.items():
        audit.close(oxy[step], frame[:, 0, 4:7], 1e-10)
        checks.append(audit.frame(frame, start, t[step // 64], charge))
    require(
        not n or (0 < t[:, 1].min() and t[:, 1].max() < 1500 and t[-1, 1] > 50),
        "Abnormal temperature",
    )
    stats = {k: max(y[k] for y in checks) for k in checks[0]}
    if n >= 8192:
        y = np.stack(list(oxy.values()))[n // 512 :]
        counts, wave, near = structure.histogram(y[1:])
        msd = structure.displacements(y)[::16]
        require(len(msd) == n // 8192, "Missing displacements")
        chunk = t[n // 128 + 1 :]
        summary = structure.summary(chunk, counts, wave, near, msd)
        summary["blocks_atm"] = chunk[:, 14].reshape(-1, 64).mean(axis=1).tolist()
        summary["Tmax_K"] = float(t[:, 1].max())
        np.savez(dest / "observables.npz", thermo=t, counts=counts, wave=wave, near=near, msd=msd)
    else:
        summary = dict(first=t[0].tolist(), last=t[-1].tolist())
    receipt = dict(
        command=cmd,
        case=case,
        limits=stats,
        seconds=time.monotonic() - start_time,
        loop=duration,
        ms_per_step=1000 * duration / n if n else None,
        scale=scale,
        strength=strength,
        summary=summary,
        files={p.name: digest(p) for p in dest.iterdir() if p.is_file()},
        engine=digest(a.engine),
        mpiexec=digest(a.mpi),
        fftw=digest(a.fftw),
        program=digest(__file__),
        calibration=CALIBRATION,
    )
    save(dest / "receipt.json", receipt)
    print(dest.name, n, duration, summary.get("pressure_atm", t[0, 14]), flush=True)
    return t[0], full[0][:, :, 10:13], receipt


def preflight(a, folder, dest, x, strength):
    h = 1e-4
    t, f, _ = run(a, folder, dest / "original", x, 1, 0, 0, 0)
    u, g, _ = run(a, folder, dest / "changed", x, 1, strength, 0, 0)
    e, p, force = radial.TAIL.response(x, w.BOX)
    diff = dict(
        energy=abs(u[3] - t[3] - strength * e),
        force=float(np.max(abs(g - f - strength * force))),
        pressure=abs(u[14] - t[14] - strength * p),
    )
    require(
        diff["energy"] < 1.0e-4 and diff["force"] < 1.0e-4 and diff["pressure"] < 0.02, str(diff)
    )
    lo = run(a, folder, dest / "lo", x, 1 - h, strength, 0, 0)[0][3]
    hi = run(a, folder, dest / "hi", x, 1 + h, strength, 0, 0)[0][3]
    finite = (lo - hi) * w.NKTV2P / (6 * h * w.BOX**3)
    require(abs(finite - u[14]) < 10, "Pressure inconsistent with strain")
    _, _, smoke = run(a, folder, dest / "smoke", x, 1, strength, 64, 137)
    print(
        save(
            dest / "passed.json",
            dict(
                error=diff,
                com=u[14],
                strain=finite,
                mode=a.mode,
                program=digest(__file__),
                strength=strength,
                smoke=smoke["limits"],
            ),
        )
    )


def main(a):
    folder = calibration.inputs(a.parent, a.mode)
    config = source(a)
    strength = config["strength"]
    require(
        radial.TAIL.table(folder, strength)
        == (a.root / f"records/{a.mode}-trial.table").read_text(),
        "Different trial",
    )
    frames = calibration.frames(a.snapshots, a.mode, a.origin)
    x = calibration.wrapped(frames[65536][:, :, 4:7])
    out = a.root / "runs" / a.name
    require(a.name == Path(a.name).name and not out.exists(), "Provide a new run name")
    if a.check:
        preflight(a, folder, out, x, strength)
    else:
        permit = read(a.root / "runs" / a.permit / "passed.json")
        require(
            permit["strength"] == strength
            and permit["mode"] == a.mode
            and permit["program"] == digest(__file__)
            and a.seed > 0
            and a.steps >= 8192,
            "Preflight needed",
        )
        run(a, folder, out, x, 1, 0 if a.reference else strength, a.steps, a.seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parent", "snapshots", "engine", "mpi", "fftw"):
        p.add_argument(key, type=Path)
    p.add_argument("mode", choices=("S", "P"))
    p.add_argument("name")
    p.add_argument("--ranks", type=int, default=4)
    p.add_argument("--origin", type=int, choices=w.SEEDS, default=137)
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--steps", type=int, choices=STEPS, default=16384)
    p.add_argument("--check", action="store_true")
    p.add_argument("--reference", action="store_true")
    p.add_argument("--permit")
    main(p.parse_args())
