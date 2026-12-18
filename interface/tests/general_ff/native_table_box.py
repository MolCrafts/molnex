"""LAMMPS-only acceptance path for the rigid 26A cubic table overlay."""

from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from cross_domain.freeze import LOCK, OUT
from native_switches import run_engine
from native_tables import frames
from native_tables.export import execute
from native_tables.oracle import derivatives
from native_tables.periodic import FILES
from nonbonded.identity import digest, read, save
from nonbonded.pair_check import peak
from nonbonded.pair_export import REAL
from periodic_check import L, ewald


def read_frames(work, log, spec, params):
    n = spec["atoms"]
    b = params["box_A"]
    header = "Step PotEng E_coul E_long E_vdwl E_mol KinEng TotEng".split()
    lines = log.splitlines()
    (pos,) = [j for j, s in enumerate(lines) if s.split() == header]
    steps = np.arange(0, spec["steps"] + 1, spec["save_every"])
    thermo = np.loadtxt(lines[pos + 1 : pos + len(steps) + 1], ndmin=2)
    np.testing.assert_array_equal(thermo[:, 0], steps)
    np.testing.assert_array_equal(thermo[:, 5], 0)
    np.testing.assert_allclose(thermo[:, 1], thermo[:, 2:5].sum(1), atol=1e-8, rtol=0)
    np.testing.assert_allclose(thermo[:, 7], thermo[:, 1] + thermo[:, 6], atol=1e-8, rtol=0)
    expect = []
    for v in params["instances"]:
        if v["start_id"] != len(expect) + 1:
            raise ValueError("Bad molecule mapping")
        t = params["templates"][v["name"]]
        for typ, q in zip(t["type_id"], t["q"], strict=True):
            expect.append([len(expect) + 1, v["molecule"], typ, q])
    result = []
    with mp.io.lammps.LammpsDumpReader(work / "frames.dump") as dump:
        for f, step in zip(dump, steps, strict=True):
            row = frames.dump_rows(
                f,
                frames.IDENTITY + frames.UNWRAPPED + frames.FORCE,
                n,
                step=step,
                pbc=[True] * 3,
            )
            if not f.box.approx_eq(mp.Box.cube(b), 1e-12):
                raise ValueError("Unexpected simulation box")
            np.testing.assert_allclose(row[:, :4], expect, rtol=0, atol=1e-12)
            result.append(row[:, 4:])
    frame = np.stack(result)
    if (
        not np.isfinite(frame).all()
        or not np.isfinite(thermo).all()
        or frame.shape != (len(steps), n, 6)
    ):
        raise ValueError("Invalid trajectory")
    return frame[:, :, :3], frame[:, :, 3:], np.asarray(expect), thermo


def reference(x, force, info, thermo, params, verify):
    q = info[:, 3]
    m = info[:, 1]
    scale = (m[:, None] != m[None, :]).astype(float)
    if params["box_A"] != L:
        raise ValueError("Wrong verification cell")
    e, f, contact = derivatives(params, x, verify)
    if verify and not min(contact.values()) > 0:
        raise ValueError("Incomplete coverage")
    total, components, errors, terms = [], [], [], []
    for i in range(len(x)):
        v, y = ewald(x[i], q, scale, 0.36, REAL)
        if i in (0, len(x) // 2, len(x) - 1):
            u, z = ewald(x[i], q, scale, 0.42, REAL)
            np.testing.assert_allclose(u, v, rtol=0, atol=1e-8)
            np.testing.assert_allclose(z, y, rtol=0, atol=1e-8)
        errors.append(peak(f[i] + y - force[i]))
        total.append(abs(e[i] + v - thermo[i, 1]))
        components.append(abs(v - thermo[i, 2] - thermo[i, 3]))
        terms.append(abs(e[i] - thermo[i, 4]))
    return dict(
        energy=float(max(total)),
        force=max(errors),
        coulomb=float(max(components)),
        short=float(max(terms)),
        contact=contact,
        frames=len(x),
        graph_checked=verify,
    )


def evaluate(folder, work, log, verify):
    folder = Path(folder)
    meta = read(folder / "inference.json")
    req = read(folder / "request.json", meta["request"])
    spec = read(folder / "deck.json", meta["deck"])
    params = read(folder / "parameters.json", spec["parameters"])
    if (
        spec["network_calls_per_step"] != 0
        or spec["files"] != {f: digest(folder / f) for f in FILES}
        or spec["charges"] != digest(folder / "charges.tsv")
        or params["frozen"] != OUT
        or params["input"] != LOCK
        or params["polarization"]
        or params["permanent_rank"]
        or "Dangerous builds = 0" not in log
    ):
        raise ValueError("Unexpected native run")
    x, f, info, thermo = read_frames(work, log, spec, params)
    b = params["box_A"]
    start = np.concatenate([np.asarray(g["copies"]).reshape(-1, 3) for g in req["templates"]])
    delta = mp.Box.cube(b).delta(x[0], start, minimum_image=True)
    np.testing.assert_allclose(delta, 0.0, rtol=0, atol=1e-10)
    rigidity = 0.0
    for k in np.unique(info[:, 1]):
        y = x[:, info[:, 1] == k, :]
        i, j = np.triu_indices(y.shape[1], 1)
        r = mp.Box(mp.core.Cell.undefined()).bond_lengths(y, np.column_stack((i, j)))
        rigidity = max(rigidity, peak(r - r[0]))
    drift = peak(thermo[:, 7] - thermo[0, 7]) / spec["molecules"]
    dt = float(re.search(r"Loop time of (\S+)", log).group(1))
    out = dict(
        deck=meta["deck"],
        inference=digest(folder / "inference.json"),
        solver=spec["solver"],
        templates=meta["graphs"],
        molecules=spec["molecules"],
        atoms=spec["atoms"],
        types=spec["atom_types"],
        curves=spec["curves"],
        steps=spec["steps"],
        loop_seconds=dt,
        drift_per_molecule=drift,
        rigidity=rigidity,
        minimum_energy=float(thermo[:, 1].min()),
        net_force=peak(f.sum(1)),
        bytes={name: (folder / name).stat().st_size for name in FILES},
    )
    if b == L:
        ref = reference(x, f, info, thermo, params, verify)
        out["independent"] = ref
        limit = 5e-5 if spec["solver"] == "ewald" else 2e-3
        if max(ref["energy"], ref["force"], ref["coulomb"], ref["short"]) > limit:
            raise ValueError(out)
    if rigidity > 1e-8 or drift > 1e-3:
        raise ValueError(out)
    return out, (x, f, info, thermo)


def run(args):
    reports, dumps = {}, {}
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    for name in ("mix", "shifted", "mesh", "binary", "water"):
        folder = out / name
        request = read(args.requests / (name + ".json"))
        if args.compact:
            request["compact"] = True
        execute(args.weights, request, folder)
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            log = run_engine(folder, work, FILES, args.lmp, args.lib)
            (folder / "engine.log").write_text(log)
            report, values = evaluate(folder, work, log, name == "mix")
            np.savez_compressed(
                folder / "audit.npz", x=values[0], f=values[1], site=values[2], thermo=values[3]
            )
            report["trajectory"] = digest(folder / "audit.npz")
            dumps[name] = values
            reports[name] = report
            print(name, report, flush=True)
    shifted = dumps["shifted"]
    original = dumps["mix"]
    idx = np.concatenate(
        [np.where(shifted[2][:, 1] == i)[0] for i in range(reports["mix"]["molecules"], 0, -1)]
    )
    delta = mp.Box.cube(L).delta(
        original[0][0] + [5.75, -9.0, 22.125], shifted[0][0, idx], minimum_image=True
    )
    np.testing.assert_allclose(delta, 0.0, atol=1e-10, rtol=0)
    symmetry = dict(
        energy=peak(shifted[3][0, 1] - original[3][0, 1]),
        force=peak(shifted[1][0, idx] - original[1][0]),
    )
    if max(symmetry.values()) > 1e-8:
        raise ValueError(symmetry)
    print(symmetry)
    print(
        save(
            out / "report.json",
            dict(engine=digest(args.lmp), profiles=reports, symmetry=symmetry),
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "requests", "output", "lmp"):
        p.add_argument(key, type=Path)
    p.add_argument("--lib", required=True)
    p.add_argument("--compact", action="store_true")
    run(p.parse_args())
