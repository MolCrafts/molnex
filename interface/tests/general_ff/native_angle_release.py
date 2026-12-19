"""Run the paired angle checks with an unmodified official 2026 LAMMPS through MolPy."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

from angle_native import morse
from native_angle_check import SPACING, dataset, maximum
from native_angle_scan import BASE, TEST, inputs
from native_rerun import reload
from native_scans import table
from native_short_range import frames
from nonbonded.identity import digest, read, save

PROTOCOL = "fff0a417d29e11bdc21813b4ae4ab4362dff31b87408b69e302ac6c8f7273731"
OVERLAY = "fd78f9375fffb8c2df361e0cbdcb6246b3f3219e870b438a2ee324af32629119"
ARCHIVE = "56e6670161cc0e4c5a4816a95edc80c00c9507a98445d0756b9ad8b5eb29748e"
MORSE = "6e2ba7a5f25957be28c2e3b6e5584ab9eaf24cfb97ba54f93597ff743af37abe"


def engine_case(engine, source, dest, files, steps):
    if "system.in" not in files or any(digest(source / k) != v for k, v in files.items()):
        raise ValueError("Modified input")
    opts = {
        "launcher": [],
        "executable": str(engine),
        "timeout": 180,
        "env_vars": {"OMP_NUM_THREADS": "1"},
    }
    runner = mp.engine.LammpsEngine(config=mp.config.load_config({"engine": {"lammps": opts}}))
    dest.mkdir(parents=True)
    inp = [source / "system.in", *[source / k for k in sorted(files) if k != "system.in"]]
    runner.run(inp, workdir=dest, capture_output=True)
    if any(digest(dest / k) != v for k, v in files.items()):
        raise ValueError("Input changed in staging")
    path = dest / "log.lammps"
    text = path.read_text()
    report = mp.io.read_lammps_log(path)
    if (
        not text.startswith("LAMMPS (30 Sep 2026)")
        or "WARNING:" in text
        or "ERROR:" in text
        or report.warnings
        or len(report.runs) != 1
    ):
        raise ValueError((dest, text.splitlines()[0], report.warnings))
    t = report.runs[0].thermo
    if t is None or len(t) != steps or not np.isfinite(t.rows).all():
        raise ValueError("Wrong record count")
    np.testing.assert_array_equal(t["Step"], np.arange(steps))
    return text, dict(log=digest(path), dump=digest(dest / "frames.dump"))


def standalone(engine, src, out):
    sweep = read(src / "check.json", TEST)
    if sweep["terms"] != digest(Path(morse.__file__)):
        raise ValueError("Changed reference")
    reports = {}
    labels, x = dataset()
    for tag, run in sweep["results"].items():
        dest = out / tag
        text, hashes = engine_case(engine, src / tag / "input", dest, run["files"], len(x))
        xyz, force, thermo = frames(dest / "frames.dump", text, 3, len(x) - 1, False)
        en = thermo[:, 1].reshape(len(labels), 19)
        numerical = ((en[:, 10:] - en[:, 1:10]) / (2 * SPACING)).reshape(len(labels), 3, 3)
        v, f, _ = morse.evaluate(x, region=run["region"])
        diagnostics = dict(
            energy=maximum(v - thermo[:, 1]),
            force=maximum(force - f),
            difference=maximum(force[::19] - numerical),
            coords=maximum(xyz - x),
            torque=maximum(np.cross(xyz, force).sum(1)),
            net=maximum(force.sum(1)),
        )
        if max(diagnostics.values()) >= 1.0e-6:
            raise ValueError(diagnostics)
        reports[tag] = dict(inputs=run["files"], outputs=hashes, maximum=diagnostics, frames=len(x))
        print(tag, diagnostics, flush=True)
    return reports


def scans(engine, book, old, source, changed, out):
    previous = read(old / "evidence/development.json", BASE)
    index = read(source / "index.json", previous["index"])["records"]
    series = read(changed / "overlay.json", OVERLAY)
    by_key = {
        r["key"]: r
        for r in read(book / "records/design.json", table.DESIGN)["records"]
        if r["role"] == "fit" and r["pilot"]
    }
    checks = {}
    if len(series["trials"]) != 8:
        raise ValueError("Pilot count")
    for key, item in series["trials"].items():
        r = by_key[index[key]["pair"]]
        plan, sites, truth = inputs(source / key, r, index[key])
        runs = {}
        data = []
        for mode, folder in (("base", source / key), ("added", changed / key)):
            files = (
                plan["files"] if mode == "base" else {k: item["files"][k] for k in plan["files"]}
            )
            if mode == "added" and any(
                files[k] != v for k, v in plan["files"].items() if k != "system.in"
            ):
                raise ValueError("Changed parameters")
            root = out / key / mode
            text, runs[mode] = engine_case(engine, folder / "scan", root / "engine", files, 10)
            (root / "first").symlink_to((folder / "first").resolve(), target_is_directory=True)
            _, x, g, t, e = reload(root, plan, text)
            np.testing.assert_allclose(x, truth["x"], atol=1e-10, rtol=0)
            data.append((x, g, t, e))
        (x, g, t, e), (_, h, u, v) = data
        d, f, _ = morse.evaluate(x[:, sites])
        delta = np.zeros_like(h)
        delta[:, sites] = f
        stats = dict(
            baseline_energy=maximum(e - truth["energy"]),
            baseline_force=maximum(g - truth["f"]),
            added_energy=maximum(v - item["energy"]),
            energy=maximum(v - e - d),
            force=maximum(h - g - delta),
            overlay=maximum(u[:, 3] - t[:, 3] - d),
            electrostatic=maximum(u[:, 2] - t[:, 2]),
        )
        if max(stats.values()) >= 1.0e-6:
            raise ValueError((key, stats))
        checks[key] = dict(hashes=runs, maximum=stats)
        print(key, stats, flush=True)
    return checks


def run(root, official, book, old, source, changed, sweep, out, stamp):
    src = official / "lammps-stable_30Sep2026/src"
    engine = official / "build/lmp"
    if (
        not stamp
        or digest(engine) != stamp
        or digest(root / "evidence/engine.md") != PROTOCOL
        or digest(src / "MOLECULE/pair_hbond_dreiding_morse.cpp") != MORSE
        or digest(official / "release.tar.gz") != ARCHIVE
    ):
        raise ValueError("Unexpected release")
    out.mkdir()
    controls = standalone(engine, sweep, out)
    panel = scans(engine, book, old, source, changed, out)
    print(
        save(
            out / "report.json",
            dict(
                spec=PROTOCOL,
                source=ARCHIVE,
                binary=stamp,
                reference=TEST,
                overlay=OVERLAY,
                build=digest(official / "build/CMakeCache.txt"),
                molpy=mp.__version__,
                code=digest(Path(__file__)),
                controls=controls,
                results=panel,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "official", "book", "old", "source", "changed", "sweep", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("stamp")
    run(**vars(p.parse_args()))
