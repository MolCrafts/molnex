"""Replay the Medium native files in isolated directories with the external CPU executable."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from matched_source import MATCHED
from pair_panel import digest, read, write

from native_cloud import run as periodic
from native_matched import run as matched

ENGINE = "e7f9f0675b63d0ec9014ce93f8ae90f3794df40c8c9ffac26bae06601f9e69af"
LIBRARY = "561f7f126f3d059ac83d395a9a1f9bcb5e86fdb9bca05fd911295aa67dfed4da"
MODES = ("effective", "point", "cloud", "compact")


def checked_engine(engine):
    if digest(engine) != ENGINE or digest(engine.with_name("liblammps.so")) != LIBRARY:
        raise ValueError("Wrong reference binary")


def dimer(root, engine, libs, workers):
    data = root / "matched"
    book = read(data / "analysis/report.json")
    directory = data / "native"
    if book["mapping"] != digest(data / "analysis/mapping.json"):
        raise ValueError("Changed atom mapping")
    for k in MATCHED:
        if digest(data / f"analysis/{k}.npz") != book["blocks"][str(k)]["hash"]:
            raise ValueError("Changed force reference")
    with ThreadPoolExecutor(workers) as pool:
        futures = [
            pool.submit(matched, data, engine, libs, directory, k, kind)
            for k in MATCHED
            for kind in MODES[:3]
        ]
        runs = [f.result() for f in futures]
    frames = sum(r["frames"] for r in runs)
    if len(runs) != 9 or frames != 1320:
        raise ValueError("Incomplete native checks")
    report = dict(
        engine=ENGINE,
        library=LIBRARY,
        report=digest(data / "analysis/report.json"),
        runs=runs,
        frames=frames,
        geometries=440,
        maximum={
            k: max(r[k] for r in runs) for k in ("energy", "force", "lj_table", "electrostatics")
        },
    )
    write(directory / "verification.json", report)
    print("dimer", report["maximum"], flush=True)


def simulate(root, engine, libs, workers, task):
    path = root / "periodic"
    dest = path / "analysis" / task
    decks = path / "decks"
    info = read(path / "exports.json")
    with ThreadPoolExecutor(workers) as pool:
        jobs = []
        for kind in MODES:
            native = read(path / "exports" / kind / "export.json", info[kind]["export"])
            deck = decks / kind
            if (
                digest(deck / "manifest.json") != native["records"]["manifest.json"]
                or digest(deck / "in.dynamics") != info[kind]["dynamics"]
                or native["native"] != info[kind]["native"]
            ):
                raise ValueError("Inconsistent native dependency mapping")
            target = dest / kind
            if not (target / "checks.json").exists():
                jobs.append(pool.submit(periodic, deck, engine, libs, target, task))
        for f in jobs:
            f.result()
    runs = {}
    for kind in MODES:
        item = read(dest / kind / "checks.json")
        if (
            item["engine"] != ENGINE
            or digest(decks / kind / "manifest.json") != item["files"]
            or digest(decks / kind / ("in." + task)) != item["script"]
        ):
            raise ValueError("Mismatched input or binary")
        data = item[task]
        if task == "dynamics":
            if (
                digest(dest / kind / "trajectory.dump") != item["trajectory"]
                or data["steps_each"] != 4000
                or data["step_fs"] != 0.25
                or data["max_abs_drift_kcal_per_atom"] >= 0.002
            ):
                raise ValueError("Incomplete MD validation")
        elif digest(dest / kind / "forces.npz") != data["forces"]:
            raise ValueError("Missing force dumps")
        runs[kind] = {k: v for k, v in data.items() if k not in ("nvt", "nve")}
    result = dict(
        engine=ENGINE,
        library=LIBRARY,
        simulations=runs,
        checks={k: digest(dest / k / "checks.json") for k in MODES},
    )
    if task == "static":
        base = runs["cloud"]["energy"]["ewald"]
        compact = runs["compact"]["energy"]["ewald"]
        with np.load(dest / "compact/forces.npz") as a, np.load(dest / "cloud/forces.npz") as b:
            delta = a["ewald"] - b["ewald"]
        result["spline_comparison"] = dict(
            energy_per_atom=abs(compact["PotEng"] - base["PotEng"]) / 7800,
            force_rms=float(np.sqrt(np.sum(delta**2) / 7800)),
            force_max=float(np.linalg.norm(delta, axis=1).max()),
        )
        for kind in MODES:
            values = runs[kind]["energy"]["ewald"]
            for key in ("E_bond", "E_angle", "E_dihed", "E_impro"):
                np.testing.assert_allclose(values[key], base[key], rtol=0, atol=1e-8)
        for key in ("E_coul", "E_long"):
            np.testing.assert_allclose(
                runs["point"]["energy"]["ewald"][key], base[key], rtol=0, atol=1e-8
            )
        print("spline", result["spline_comparison"], flush=True)
    write(dest / "verification.json", result)
    print(task, "verified", len(runs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("static", "dynamics", "dimer"))
    p.add_argument("root", type=Path)
    p.add_argument("engine", type=Path)
    p.add_argument("--library-path", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    exe = a.engine.resolve()
    checked_engine(exe)
    if a.task == "dimer":
        dimer(a.root, exe, a.library_path, a.workers)
    else:
        simulate(a.root, exe, a.library_path, a.workers, a.task)
