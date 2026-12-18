"""Single-point native AMOEBA tests for the R1 non-additive electrostatic term."""

from __future__ import annotations

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from native_rigid_cost import BINARY, LIBRARY
from native_switches import run_engine
from native_tables import frames
from nonbonded.identity import digest, read, save
from three_body import local, samples


def one(a, task):
    tag, label, x, entry = task
    folder = a.root / "inputs" / tag / label
    if entry["files"] != {f: digest(folder / f) for f in local.FILES}:
        raise ValueError("File mismatch")
    report = a.root / "validation/engine" / tag
    report.mkdir(exist_ok=True, parents=True)
    logfile = report / (label + ".log")
    with tempfile.TemporaryDirectory() as box:
        w = Path(box)
        try:
            out = run_engine(folder, w, list(local.FILES), a.lmp, a.lib)
        finally:
            if (w / "log.lammps").is_file():
                logfile.write_text((w / "log.lammps").read_text())
        rows = frames.single_dump(
            w / "frames.dump", ("id", "x", "y", "z", *frames.FORCE), len(x), step=0
        )
    np.testing.assert_array_equal(rows[:, 0], np.arange(1, len(x) + 1))
    np.testing.assert_allclose(rows[:, 1:4], x, atol=1e-12, rtol=0.0)
    lines = out.splitlines()
    header = "Step PotEng E_coul E_vdwl E_mol KinEng TotEng c_parts[4] c_parts[5]".split()
    (j,) = [i for i, row in enumerate(lines) if row.split() == header]
    t = np.fromstring(lines[j + 1], sep=" ")
    if (
        t.size != 9
        or not np.isfinite(rows).all()
        or not np.isfinite(t).all()
        or t[0] != 0
        or abs(t[1] - t[2]) > 1e-10
        or abs(t[1] - t[7] - t[8]) > 1e-8
    ):
        raise ValueError("Inconsistent native output")
    err = float(t[8] - entry["energies"][0])
    return dict(
        tag=tag,
        label=label,
        energy=float(t[8]),
        deviation=err,
        log=digest(logfile),
        net_force=float(abs(rows[:, 4:].sum(0)).max()),
    )


def run(a):
    record = read(a.root / "validation/local.json", a.local_hash)
    if (
        digest(a.lmp) != BINARY
        or digest(a.lmp.parent / "liblammps.so") != LIBRARY
        or record["code"] != digest(Path(local.__file__))
    ):
        raise ValueError("Changed model or binary")
    data = samples.load(a.root, record["input"])
    jobs = [
        (e["tag"], k, x, record["cases"][e["tag"]]["subsets"][k])
        for e in data["entries"]
        for k, _, x in samples.subsets(e, data["catalog"])
    ]
    if a.pilot:
        jobs = [t for t in jobs if t[0] in ("01a", "03b", "11c", "16a", "20b", "23a")]
    results = {}
    worst = 0.0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, r in enumerate(pool.map(lambda item: one(a, item), jobs), 1):
            results.setdefault(r["tag"], {})[r["label"]] = r
            worst = max(worst, abs(r["deviation"]))
            if i % 20 == 0 or i == len(jobs):
                print(i, len(jobs), worst, flush=True)
    errors = {}
    for tag, values in results.items():
        if set(values) != set(samples.LABELS):
            raise ValueError("Incomplete group")
        delta = values["abc"]["energy"] - sum(values[k]["energy"] for k in ("ab", "bc", "ca"))
        errors[tag] = delta - record["cases"][tag]["difference"][0]
    h = save(
        a.root / "validation" / ("pilot.json" if a.pilot else "native.json"),
        dict(
            code=digest(Path(__file__)),
            model=a.local_hash,
            binary=BINARY,
            library=LIBRARY,
            pilot=a.pilot,
            count=len(jobs),
            worst=worst,
            passed=worst <= 1e-5,
            results=results,
            diff=errors,
        ),
    )
    print(h, flush=True)
    if worst > 1.0e-5:
        raise ValueError("AMOEBA error exceeds tolerance")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "lmp"):
        p.add_argument(name, type=Path)
    p.add_argument("lib")
    p.add_argument("local_hash")
    p.add_argument("--pilot", action="store_true")
    run(p.parse_args())
