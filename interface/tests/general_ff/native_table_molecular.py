"""Validate the whole periodic molecular-id split with an independent Ewald sum."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import statistics
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from scipy.special import erfc

from native_switches import run_engine
from native_table_box import read_frames
from native_table_resolved import neutral
from native_tables.examples import ethanol
from native_tables.export import execute
from native_tables.oracle import derivatives
from native_tables.periodic import FILES
from nonbonded.identity import digest, read, save
from nonbonded.pair_check import peak
from nonbonded.pair_export import REAL
from periodic_check import L, ewald

PROTOCOL = "76650e068e5227c06e34a038deddadf037f9a2094b035a396e0214b286a38f00"
MESH = "167ee3d1e540b0d1951cb079496b87065d23eb7a0ddd0f2e805428f659da09d5"
PREVIOUS = "96003d0f88c9ebe580bf18550faaf11256cfbf4058a8efad7ebb6f07b27e84c1"


def independent(p, x, f, info, thermo, compile_check):
    box = p["box_A"]
    if box not in (26.0, L):
        raise ValueError("Expected a 26 or 32 Å control")
    m, q = info[:, 1], info[:, 3]
    scale = (m[:, None] != m[None, :]).astype(float)
    es, fs, contact = derivatives(p, x, compile_check)
    ii, jj = np.triu_indices(x.shape[1], 1)
    r = mp.Box.cube(box).bond_lengths(x, np.column_stack((ii, jj)))
    raw = (erfc(0.36 * r) - (1.0 - scale[ii, jj])) * (r < 12.0)
    expected = (REAL * (q[ii] * q[jj]) * raw / r).sum(1)
    err = peak(expected + es - thermo[:, 4])
    np.testing.assert_array_equal(thermo[:, 2], 0.0)
    samples = np.arange(0, len(x), 32 if len(x) == 513 else 1)
    errors = []
    for i in samples:
        v, g = ewald(x[i], q, scale, 0.42, REAL, box)
        if i in (0, len(x) - 1):
            u, h = ewald(x[i], q, scale, 0.36, REAL, box)
            np.testing.assert_allclose(v, u, rtol=0.0, atol=1e-8)
            np.testing.assert_allclose(g, h, rtol=0.0, atol=1e-8)
        errors.append([abs(v + es[i] - thermo[i, 1]), peak(g + fs[i] - f[i])])
    en, force = np.asarray(errors).max(0)
    return dict(
        total=float(en),
        force=float(force),
        real=err,
        contact=contact,
        real_checks=len(x),
        total_checks=len(samples),
        fullgraph=compile_check,
    )


def assess(folder, work, log):
    meta = read(folder / "inference.json")
    spec = read(folder / "deck.json", meta["deck"])
    p = read(folder / "parameters.json", spec["parameters"])
    request = read(folder / "request.json", meta["request"])
    if (
        spec["files"] != {k: digest(folder / k) for k in FILES}
        or spec["network_calls_per_step"]
        or spec["native_grid"] != 8193
        or spec["internal_grid"] != 2049
        or spec["ewald_alpha"] != 0.36
        or spec["curves"] != spec["atom_types"] * (spec["atom_types"] + 1)
        or "Dangerous builds = 0" not in log
        or "G vector (1/distance) = 0.36" not in log
    ):
        raise ValueError("Invalid native setup")
    x, f, info, thermo = read_frames(work, log, spec, p)
    start = np.concatenate(
        [np.asarray(g["copies"]).reshape(-1, 3) for g in request["templates"]]
    )
    box = p["box_A"]
    delta = mp.Box.cube(box).delta(x[0], start, minimum_image=True)
    np.testing.assert_allclose(delta, 0.0, rtol=0.0, atol=1e-10)
    rigidity = 0.0
    for tag in np.unique(info[:, 1]):
        y = x[:, info[:, 1] == tag]
        i, j = np.triu_indices(y.shape[1], 1)
        r = mp.Box(mp.core.Cell.undefined()).bond_lengths(y, np.column_stack((i, j)))
        if np.max(r) >= 12.0 or np.min(r) <= 0.45:
            raise ValueError("Rigid body outside support")
        rigidity = max(rigidity, peak(r - r[0]))
    drift = peak(thermo[:, -1] - thermo[0, -1]) / spec["molecules"]
    dt = float(re.search(r"Loop time of (\S+)", log).group(1))
    np.savez_compressed(folder / "audit.npz", x=x, f=f, site=info, thermo=thermo)
    report = dict(
        deck=meta["deck"],
        input=meta["request"],
        inference=digest(folder / "inference.json"),
        files=spec["files"],
        trajectory=digest(folder / "audit.npz"),
        atoms=spec["atoms"],
        solver=spec["solver"],
        templates=meta["graphs"],
        molecules=spec["molecules"],
        steps=spec["steps"],
        curves=spec["curves"],
        types=spec["atom_types"],
        net=peak(f.sum(1)),
        drift_per_molecule=drift,
        rigidity=rigidity,
        loop_seconds=dt,
        bytes={k: (folder / k).stat().st_size for k in FILES},
    )
    passed = rigidity <= 1e-8 and drift <= 1e-3
    if box in (26.0, L):
        score = independent(p, x, f, info, thermo, folder.name == "mix")
        report["independent"] = score
        tol = 1.0e-5 if spec["solver"] == "ewald" else 2.0e-3
        passed = passed and score["real"] <= 1e-5 and max(score["total"], score["force"]) <= tol
    report["passed"] = passed
    print(folder.name, passed, dt, drift, report.get("independent"), flush=True)
    return report, (x[0], f[0], info, thermo[0, 1])


def case_input(study, name):
    if name == "ethanol_mesh":
        return dict(ethanol(), solver="pppm")
    if name == "ethanol":
        return ethanol()
    if name == "neutral":
        req = neutral()
        req.pop("compact")
    else:
        req = read(study / "requests" / (name + ".json"))
    return dict(req, method="molecular")


def run(args):
    improved = args.stage.startswith("mesh")
    protocol = MESH if improved else PROTOCOL
    version = "accurate" if improved else "molecular"
    if improved and digest(args.study / "evidence/mesh.md") != MESH:
        raise ValueError("Changed reciprocal test")
    if args.stage.endswith("time"):
        return timing(args, version=version, protocol=protocol)
    out = args.study / version
    out.mkdir(parents=True, exist_ok=True)
    reports, state = {}, {}
    cases = ("mix", "neutral", "ethanol", "binary", "shifted")
    extra = ("mesh", "ethanol_mesh", "water") if improved else ("mesh", "water")
    for name in (*extra, *cases):
        folder = out / name
        request = case_input(args.study, name)
        if not folder.exists():
            execute(args.weights, request, folder)
        elif read(folder / "request.json") != request:
            raise ValueError("Different input")
        deck = read(folder / "deck.json")
        if request["solver"] == "pppm":
            if improved:
                if deck["assignment_order"] != 7 or deck["tolerance"] != 1e-7:
                    raise ValueError("Expected seventh order mesh")
            elif deck["tolerance"] != 1e-6:
                raise ValueError("Wrong legacy code")
        elif improved and digest(folder / "deck.json") != digest(
            args.study / "molecular" / name / "deck.json"
        ):
            raise ValueError("Changed direct sum")
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            log = run_engine(folder, work, FILES, args.lmp, args.lib)
            if improved and request["solver"] == "pppm" and "stencil order = 7" not in log:
                raise ValueError("Unexpected mesh")
            (folder / "engine.log").write_text(log)
            report, values = assess(folder, work, log)
            reports[name] = report
            state[name] = values
            save(folder / "report.json", report)
    x, f, _, e = state["mix"]
    y, g, site, v = state["shifted"]
    idx = np.concatenate(
        [np.where(site[:, 1] == i)[0] for i in range(reports["mix"]["molecules"], 0, -1)]
    )
    dx = mp.Box.cube(L).delta(x + [5.75, -9.0, 22.125], y[idx], minimum_image=True)
    np.testing.assert_allclose(dx, 0.0, atol=1e-10, rtol=0.0)
    symmetry = dict(energy=peak(e - v), force=peak(f - g[idx]))
    if max(symmetry.values()) > 1e-8 or not all(row["passed"] for row in reports.values()):
        raise ValueError("Molecular table validation failed")
    if any(reports[k]["independent"]["real_checks"] != 513 for k in ("neutral", "ethanol")):
        raise ValueError("Wrong number of independent checks")
    print(
        save(
            out / "report.json",
            dict(engine=digest(args.lmp), protocol=protocol, cases=reports, symmetry=symmetry),
        )
    )


def timing(args, *, version="molecular", protocol=PROTOCOL):
    if list(os.sched_getaffinity(0)) != read(args.study / "timing/choice.json")["cpu"]:
        raise ValueError("Different CPU")
    results = {"boxes": [], version: []}
    for j in range(4):
        for key in list(results)[::-1] if j % 2 else results:
            folder = args.study / key / "water"
            spec = read(folder / "deck.json")
            p = read(folder / "parameters.json", spec["parameters"])
            if spec["files"] != {k: digest(folder / k) for k in FILES}:
                raise ValueError("Different water benchmark")
            with tempfile.TemporaryDirectory() as d:
                work = Path(d)
                src = work / "files"
                src.mkdir()
                for name in FILES:
                    shutil.copyfile(folder / name, src / name)
                path = src / "system.in"
                text = (
                    path.read_text()
                    .replace("run 1024", "run 96")
                    .replace("custom 128", "custom 48")
                    .replace("thermo 128", "thermo 48")
                )
                path.write_text(text)
                log = run_engine(src, work, FILES, args.lmp, args.lib)
                _, _, _, t = read_frames(work, log, dict(spec, steps=96, save_every=48), p)
                ms = (
                    float(
                        re.search(
                            r"Loop time of (\S+) on 1 procs for 96 steps with 2187 atoms", log
                        ).group(1)
                    )
                    * 1000
                    / 96
                )
                values = dict(
                    deck=digest(folder / "deck.json"),
                    setup=digest(path),
                    ms=ms,
                    drift=peak(t[:, -1] - t[0, -1]) / 729,
                )
                print(j, key, ms, values["drift"], flush=True)
                results[key].append(values)
    med = {k: statistics.median(row["ms"] for row in group) for k, group in results.items()}
    print(
        save(
            args.study / "timing" / (version + ".json"),
            dict(
                protocol=protocol,
                timing=results,
                median_ms=med,
                speedup=med["boxes"] / med[version],
            ),
        ),
        med,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("validate", "time", "mesh", "mesh-time"))
    for key in ("study", "weights", "lmp"):
        p.add_argument(key, type=Path)
    p.add_argument("--lib", required=True)
    opt = p.parse_args()
    if digest(opt.study / "evidence/molecular.md") != PROTOCOL or read(
        opt.study / "boxes/report.json", PREVIOUS
    )["engine"] != digest(opt.lmp):
        raise ValueError("Changed protocol")
    torch.set_num_threads(1)
    run(opt)
