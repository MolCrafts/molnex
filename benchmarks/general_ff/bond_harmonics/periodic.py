"""Read unwrapped periodic frames and independently differentiate the augmented potential."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from bond_harmonics import attach, export, head
from native_torsion import contract, reference
from torsion_scan import common as c

PARENT = "d56daad2579de091744a65f811ad7667dad053cf06314c4cc82aa3149a175c0b"
LOCK = "78d9358998ed641beb25f1c7b3b9ab99291348bc80f547baf682c7784c3e6138"


def frames(work, params, deck):
    log = work / "log.lammps"
    text = " ".join(log.read_text().split())
    n, order = deck["mesh"]
    flags = [
        "LAMMPS (22 Jul 2025 - Update 4)",
        "dihedral_style multi/harmonic",
        "include mpole polar bond dihedral",
        "AMOEBA group count: 4",
        f"multipole: cut 12 aewald 0.36 bsorder {order} FFT {n} {n} {n}",
        f"polar: cut 12 aewald 0.37 bsorder {order} FFT {n} {n} {n}",
        "mscale 0 0 0.8333333333333334 1",
        "fix advance all nve",
        "Dangerous builds = 0",
        "Total wall time:",
    ]
    missing = [k for k in flags if k not in text]
    c.require(
        not missing and "WARNING:" not in text and "ERROR:" not in text,
        ("Wrong integration", missing),
    )
    h = mp.io.read_lammps_log(log)
    (run,) = h.runs
    t = run.thermo.rows
    c.require(
        run.thermo.columns
        == (
            "Step PotEng E_coul E_vdwl E_mol KinEng TotEng "
            "c_parts[4] c_parts[5] E_bond E_angle E_dihed"
        ).split()
        and not h.warnings
        and np.isfinite(t).all()
        and t.shape == (9, 12),
        "Wrong thermo data",
    )
    np.testing.assert_array_equal(t[:, 0], np.arange(0, 257, 32))
    for j, ids in [(1, [2, 3, 4]), (2, [7, 8]), (4, [9, 10, 11]), (6, [1, 5])]:
        np.testing.assert_allclose(t[:, j], t[:, ids].sum(1), rtol=0.0, atol=1.0e-9)
    expected = []
    for rec in params["instances"]:
        template = params["templates"][rec["name"]]
        for i, q in zip(template["type_id"], template["q"], strict=True):
            expected.append([len(expected) + 1, rec["molecule"], i, q])
    columns = "id mol_id type_id charge xu yu zu fx fy fz".split()
    xyz = []
    with mp.io.lammps.LammpsDumpReader(work / "frames.dump") as dump:
        for i, r in zip(t[:, 0], dump, strict=True):
            c.require(
                r.meta["timestep"] == i and r["atoms"].keys() == columns, "Unrecognized MD frame"
            )
            np.testing.assert_array_equal(r.box.matrix, np.eye(3) * params["box_A"])
            np.testing.assert_array_equal(r.box.origin, np.zeros(3))
            block = np.column_stack([r["atoms"][k] for k in columns])
            np.testing.assert_allclose(block[:, :4], expected, atol=1.0e-11, rtol=0.0)
            xyz.append(block[:, 4:])
    xyz = np.stack(xyz)
    c.require(xyz.shape == (9, 24, 6) and np.isfinite(xyz).all(), "Incomplete trajectory")
    return xyz[:, :, :3].copy(), xyz[:, :, 3:].copy(), t


def correction(params, x, w):
    energy = np.zeros(len(x))
    force = np.zeros_like(x)
    for rec in params["instances"]:
        k = rec["name"]
        row = params["templates"][k]
        terms = params["harmonic"][k]["dihedrals"]
        if not terms:
            continue
        paths = head.paths(row, terms)
        start = rec["start_id"] - 1
        sl = slice(start, start + len(row["z"]))
        e, f = head.predict(x[:, sl], paths, w)
        energy += e
        force[:, sl, :] = f
    return energy, force


def verify(case, base, src, raw, grid, weights):
    meta = c.read(base / "input/inference.json", case["input"])
    d = c.read(base / "input/deck.json", meta["deck"])
    params = c.read(base / "input/parameters.json", d["parameters"])
    old, prior, p = attach.baseline(src)
    w = export.readout(weights, "multiple")
    work = base / "engine"
    data, program, terms = export.rewrite(
        p, (src / "system.data").read_text(), (src / "system.in").read_text(), w
    )
    c.require(
        case["engine"] == contract.SERIAL
        and case["frames"] == 9
        and case["steps"] == 256
        and meta["graph_calls_per_step"] == d["network_calls_per_step"] == 0
        and meta["graphs"] == 2
        and meta["torsion_residual"]["additional_graph_calls"] == 0
        and meta["torsion_residual"]["input_deck"] == old["deck"]
        and params["torsion_residual"]["terms"] == terms
        and {k: v for k, v in params.items() if k != "torsion_residual"} == p
        and d["mesh"] == grid
        and d["mesh"] == prior["mesh"]
        and {k.name: c.digest(k) for k in src.iterdir()} == raw
        and all(
            c.digest(work / k) == c.digest(base / "input" / k) == v for k, v in d["files"].items()
        )
        and (work / "system.in").read_text() == program
        and (work / "system.data").read_text() == data
        and all(
            d["files"][k] == v
            for k, v in prior["files"].items()
            if k not in {"system.data", "system.in"}
        )
        and case["outputs"] == {k: c.digest(work / k) for k in ("log.lammps", "frames.dump")},
        "Deck or run mismatch",
    )
    x, force, t = frames(work, params, d)
    de, df = correction(p, x, w)
    original = [reference.values(p, v) for v in x]
    e = np.stack([r[0] for r in original])
    g = np.stack([r[1] for r in original])
    e[:, -1] += de
    g += df

    def peak(z):
        return float(abs(z).max())

    obs = t[:, [7, 8, 3, 9, 10, 11]]
    metrics = {
        k: peak(e[:, i] - obs[:, i])
        for i, k in enumerate(("permanent", "induction", "short", "bond", "angle", "dihedral"))
    }
    metrics.update(
        total=peak(e.sum(1) - t[:, 1]),
        site=peak(g - force),
        net=peak(force.sum(1)),
        drift=peak(t[:, 6] - t[0, 6]) / len(p["instances"]),
    )
    c.require(all(v < contract.LIMITS[k] for k, v in metrics.items()), ("Native parity", metrics))
    c.require(
        peak(x - x[0]) > 1.0e-3 and peak(de - de[0]) > 1.0e-5 and peak(df) > 1.0e-3,
        "No motion or correction",
    )
    print(grid, metrics, flush=True)
    return dict(
        errors=metrics,
        steps=d["steps"],
        frames=len(t),
        grid=grid,
        delta_energy=de.tolist(),
        correction_force=peak(df),
        atoms=d["atoms"],
        molecules=d["molecules"],
        elapsed_fs=d["steps"] * d["timestep_fs"],
        energy=t[:, 1].tolist(),
        total=t[:, 6].tolist(),
    )


def run(root, checked, folder, driver, token):
    torch.set_num_threads(1)
    proof = c.read(folder / "status.json", token)
    c.require(
        proof["source"] == PARENT
        and proof["attach"] == c.digest(attach.__file__)
        and proof["driver"] == c.digest(driver)
        and proof["predictions"] == LOCK,
        "Unexpected MD run",
    )
    name = "ethanol-P2-256"
    samples = c.read(checked / "audit.json", PARENT)["samples"][name]["runs"]
    results = {}
    for variant, grid in [("full", [64, 8]), ("quick", [36, 7])]:
        results[variant] = verify(
            proof["cases"][variant],
            folder / variant,
            checked / name / variant,
            samples[variant]["files"],
            grid,
            root / "records/fit.json",
        )
    print(
        c.save(
            root / "records/periodic.json",
            dict(source=c.digest(__file__), predictions=LOCK, run=token, cases=results),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checked", "folder", "driver"):
        p.add_argument(name, type=Path)
    p.add_argument("token")
    run(**vars(p.parse_args()))
