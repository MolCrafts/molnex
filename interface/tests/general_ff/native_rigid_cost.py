"""Small-box electrostatic and Lennard-Jones parity and matched water timings."""

from __future__ import annotations

import argparse
import os
import re
import statistics
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from native_cost import decks
from native_switches import run_engine
from native_table_box import read_frames
from native_tables.oracle import derivatives
from nonbonded.identity import digest, read, save
from nonbonded.pair_export import REAL
from periodic_check import L, ewald

INPUT = "f15ac4ba4db69c5e011aa969435cef991989e7ad0165f9ea73b07880a376d591"
BINARY = "e7f9f0675b63d0ec9014ce93f8ae90f3794df40c8c9ffac26bae06601f9e69af"
LIBRARY = "561f7f126f3d059ac83d395a9a1f9bcb5e86fdb9bca05fd911295aa67dfed4da"
CPU = 384
SUPPLEMENT = "760ea951126c66e8b18abf0b44b58eff025622f4c39511378e50ab28c47a6878"
ADVISORY = "WARNING: For better accuracy use 'pair_modify table 0' (src/src/kspace.cpp:368)"


def lj(x, info, t):
    """Explicit unscaled, shifted intermolecular LJ over minimum-image pairs."""
    i, j = np.nonzero(np.triu(info[:, 1, None] != info[None, :, 1], 1))
    delta = mp.Box.cube(L).delta(x[j], x[i], minimum_image=True)
    distance = mp.op.vector_lengths(delta)
    sigma = np.tile(t["sigma"], len(x) // 3)
    epsilon = np.tile(t["epsilon"], len(x) // 3)
    r0 = 0.5 * (sigma[i] + sigma[j])
    u = np.sqrt(epsilon[i] * epsilon[j]) * (distance < 12.0)
    z = (r0 / distance) ** 6
    cutoff = (r0 / 12.0) ** 6
    energy = np.sum(4.0 * u * (z * (z - 1.0) - cutoff * (cutoff - 1.0)))
    vec = delta * (24.0 * u * z * (2.0 * z - 1.0) / distance**2)[:, None]
    force = np.zeros_like(x)
    np.add.at(force, i, vec)
    np.add.at(force, j, -vec)
    return energy, force


def compare(p, name, x, f, info, thermo):
    if p["box_A"] != L or len(x) != 3 or x.shape[1] != 12:
        raise ValueError("Wrong independent test")
    scale = (info[:, 1, None] != info[None, :, 1]).astype(float)
    q = info[:, 3]
    if name == "spline":
        e, g, _ = derivatives(p, x.copy(), True)
    elif name.startswith("lj"):
        e, g = zip(*(lj(y, info, p["templates"]["water"]) for y in x), strict=True)
    else:
        e, g = np.zeros(len(x)), np.zeros_like(x)
    err = []
    for j, y in enumerate(x):
        v, w = ewald(y, q, scale, 0.36, REAL)
        err.append([abs(v + e[j] - thermo[j, 1]), np.max(abs(w + g[j] - f[j]))])
    peak = np.max(err, axis=0)
    return dict(
        energy=float(peak[0]), force=float(peak[1]), frames=3, passed=bool((peak < 0.002).all())
    )


def components(log, steps, n):
    loop = re.search(rf"Loop time of (\S+) on 1 procs for {steps} steps with {n} atoms", log)
    rows = [s.strip().split("|") for s in log.splitlines() if "|" in s]
    parts = {
        v[0].strip(): float(v[2]) * 1000 / steps
        for v in rows
        if v[0].strip() in {"Pair", "Kspace", "Neigh", "Modify", "Comm", "Output", "Other"}
    }
    rebuild = int(re.search(r"Neighbor list builds = (\d+)", log).group(1))
    ms = float(loop.group(1)) * 1000 / steps
    if len(parts) != 7 or not np.isclose(sum(parts.values()), ms, rtol=0.0002, atol=0.0001):
        raise ValueError((ms, parts))
    return dict(ms=ms, parts=parts, rebuilds=rebuild)


def one(a, trial, name, index, coords, j):
    source = a.root / "decks" / trial / name
    stamp = index[trial][name]
    spec = read(source / "deck.json", stamp)
    params = read(source / "parameters.json", spec["params"])
    if (
        spec["trial"] != trial
        or spec["name"] != name
        or any(digest(source / k) != v for k, v in spec["files"].items())
    ):
        raise ValueError("Deck mismatch")
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        path = a.root / "logs" / f"{trial}-{name}-{j}.txt"
        try:
            log = run_engine(source, work, list(spec["files"]), a.lmp, a.lib)
        except ValueError:
            if not (work / "log.lammps").exists():
                raise
            log = (work / "log.lammps").read_text()
            path.with_suffix(".rejected").write_text(log)
            if not (
                name.endswith("_lookup")
                and log.startswith("LAMMPS (22 Jul 2025 - Update 4)")
                and "using 12-bit tables for long-range coulomb" in log
                and [v for v in log.splitlines() if "WARNING:" in v] == [ADVISORY]
                and "ERROR:" not in log
                and log.splitlines()[-1].startswith("Total wall time:")
            ):
                raise
        path.write_text(log)
        mesh = spec["mesh"]
        for marker in (
            "G vector (1/distance) = 0.36",
            f"grid = {mesh} {mesh} {mesh}",
            "stencil order = 7",
            "master list distance cutoff = 12.55",
        ):
            if marker not in log:
                raise ValueError("Unmatched solver " + marker)
        x, f, info, thermo = read_frames(work, log, spec, params)
        n = spec["atoms"]
        np.testing.assert_allclose(x[0], coords[:n], atol=1e-10, rtol=0.0)
        frames = x.reshape(len(x), -1, 3, 3)
        distances = np.linalg.norm(frames[:, :, :, None] - frames[:, :, None, :], axis=-1)
        if abs(distances - distances[0]).max() > 1.0e-7 or abs(info[:, 3].sum()) > 1.0e-9:
            raise ValueError("Rigid or net charge mismatch")
        displacement = float(abs(x - x[0]).max())
        if trial == "fixed" and displacement > 1.0e-6:
            raise ValueError("Unexpected motion")
        value = components(log, spec["steps"], n)
        value.update(
            displacement=displacement,
            diagnostic=name.endswith("_lookup"),
            advisory=ADVISORY if ADVISORY in log else None,
            deck=stamp,
            log=digest(path),
            drift=float(abs(thermo[:, -1] - thermo[0, -1]).max() / spec["molecules"]),
        )
        if trial == "check":
            value.update(audit=compare(params, name, x, f, info, thermo))
            np.savez(a.root / "records" / (name + ".npz"), x=x, f=f, info=info, thermo=thermo)
        print(trial, name, j, value["ms"], value["drift"], value.get("audit", {}), flush=True)
        return value


def summary(samples):
    def stats(vals):
        return dict(median=statistics.median(vals), minimum=min(vals), maximum=max(vals))

    metrics = {}
    for k, rows in samples.items():
        values = [r["ms"] for r in rows]
        ratios = [r["ms"] / ref["ms"] for r, ref in zip(rows, samples["lj"], strict=True)]
        metrics[k] = dict(
            ms=stats(values),
            relative_lj=stats(ratios),
            drift=max(r["drift"] for r in rows),
            pair=statistics.median(r["parts"]["Pair"] for r in rows),
            kspace=statistics.median(r["parts"]["Kspace"] for r in rows),
            rebuilds=[r["rebuilds"] for r in rows],
        )
    return metrics


def run(a):
    h = read(a.root / "records/decks.json", INPUT)
    path = a.root / "records/coordinates.npy"
    if (
        digest(path) != h["coords"]
        or h["source"] != digest(Path(decks.__file__))
        or h["protocol"] != decks.SPEC
        or digest(a.root / "evidence/acceptance.md") != decks.SPEC
        or os.sched_getaffinity(0) != {CPU}
        or digest(a.root / "evidence/lookup.md") != SUPPLEMENT
        or digest(a.lmp) != BINARY
        or digest(a.lmp.parent / "liblammps.so") != LIBRARY
    ):
        raise ValueError("Changed engine, inputs, affinity or protocol")
    coords = np.load(path, allow_pickle=False).reshape(-1, 3)
    common = dict(
        input=INPUT,
        supplement=SUPPLEMENT,
        source=digest(Path(__file__)),
        cpu=CPU,
        lmp=BINARY,
        library=LIBRARY,
        protocol=decks.SPEC,
    )
    ev = a.root / "evidence"
    if a.mode == "check":
        tests = {name: one(a, "check", name, h["index"], coords, 0) for name in decks.CASES}
        print(save(ev / "parity.json", dict(**common, cases=tests)), flush=True)
        if any(not v["audit"]["passed"] for v in tests.values()):
            raise ValueError("Failed control")
        return
    passed = read(ev / "parity.json", a.audit)
    if (
        not a.audit
        or set(passed["cases"]) != set(decks.CASES)
        or any(passed[k] != v for k, v in common.items())
        or any(not r["audit"]["passed"] for r in passed["cases"].values())
    ):
        raise ValueError("Missing control")
    results = {}
    for trial, order in (("fixed", decks.CASES), ("nve", decks.TRAJECTORY)):
        samples = {k: [] for k in order}
        for j in range(4):
            cycle = order if j < 2 else order[1:] + order[:1]
            for name in cycle if j % 2 == 0 else cycle[::-1]:
                samples[name].append(one(a, trial, name, h["index"], coords, j))
        results[trial] = dict(samples=samples, summary=summary(samples))
        print(trial, results[trial]["summary"], flush=True)
    print(save(ev / "timing.json", dict(**common, parity=a.audit, results=results)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lmp", type=Path)
    p.add_argument("lib")
    p.add_argument("mode", choices=("check", "measure"))
    p.add_argument("--audit")
    torch.set_num_threads(1)
    run(p.parse_args())
