"""Read recorded LAMMPS outputs with MolPy. Check the actual engine settings."""

from __future__ import annotations

import re

import molpy as mp
import numpy as np

from rank_box import export


def statuses(text, deck):
    active = deck["pewald_alpha"] is not None
    grid, order = deck["mesh"]
    required = (
        f"multipole: cut 12 aewald {export.cell.ALPHA} bsorder {order} FFT {grid} {grid} {grid}"
    )
    response = (
        f"polar: cut 12 aewald {export.cell.POLAR_ALPHA} bsorder {order} FFT {grid} {grid} {grid}"
    )
    n = deck["molecules"]
    style = "include mpole " + ("polar " if active else "") + "bond dihedral"
    normalized = " ".join(text.split())
    # LAMMPS prints the default polar grid even with the solver disabled.
    # Inspect the active pair_style and the computed columns independently.
    if (
        not text.startswith("LAMMPS (22 Jul 2025 - Update 4)")
        or "WARNING:" in text
        or "ERROR:" in text
        or f"AMOEBA group count: {n} AMOEBA" not in normalized
        or "special bond factors lj: 0 0 0 special bond factors coul: 0.5 0.5 0.5" not in normalized
        or text.count("pair table, perpetual, skip from (1)") != 2
        or "pscale 0 0 0 1 piscale 0 0 0 0 wscale 1 1 1 1 d/u scale 0 1" not in normalized
        or style not in normalized
        or required not in normalized
        or (response in normalized) != active
        or deck["ewald_alpha"] != export.cell.ALPHA
        or active
        and deck["pewald_alpha"] != export.cell.POLAR_ALPHA
    ):
        raise ValueError("Improper interaction groups, solver, neighbor lists or mesh")
    (time,) = re.findall(r"Loop time of (\S+) on 1 procs", text)
    return float(time)


def frames(work, deck, params):
    elapsed = statuses((work / "log.lammps").read_text(), deck)
    log = mp.io.read_lammps_log(work / "log.lammps")
    (run,) = log.runs
    thermo = run.thermo
    cols = "Step PotEng E_coul E_vdwl E_mol KinEng TotEng c_parts[4] c_parts[5]".split()
    if thermo.columns != cols or log.warnings:
        raise ValueError("Unexpected thermo output")
    t = thermo.rows
    steps = np.arange(0, deck["steps"] + 1, deck["save_every"])
    np.testing.assert_array_equal(steps, t[:, 0])
    np.testing.assert_array_equal(t[:, 4], 0.0)
    for a, b in ((1, (2, 3)), (2, (7, 8)), (6, (1, 5))):
        np.testing.assert_allclose(t[:, a], t[:, b].sum(1), atol=1e-9, rtol=0)
    if not params["polarization"]:
        np.testing.assert_array_equal(t[:, 8], 0.0)
    ids = []
    for inst in params["instances"]:
        if inst["start_id"] != len(ids) + 1:
            raise ValueError("Molecule order")
        template = params["templates"][inst["name"]]
        for typ, q in zip(template["type_id"], template["q"], strict=True):
            ids.append((len(ids) + 1, inst["molecule"], typ, q))
    keys = ["id", "mol_id", "type_id", "charge", "xu", "yu", "zu", "fx", "fy", "fz"]
    z = []
    box = params["box_A"]
    with mp.io.lammps.LammpsDumpReader(work / "frames.dump") as records:
        for step, f in zip(steps, records, strict=True):
            if f.meta["timestep"] != step or f["atoms"].keys() != keys:
                raise ValueError("Wrong atom columns or timesteps")
            np.testing.assert_array_equal(f.box.matrix, np.eye(3) * box)
            np.testing.assert_array_equal(f.box.origin, np.zeros(3))
            v = np.column_stack([f["atoms"][k] for k in keys])
            np.testing.assert_allclose(v[:, :4], ids, atol=1e-11, rtol=0.0)
            z.append(v[:, 4:])
    z = np.array(z)
    if (
        z.shape != (len(t), deck["atoms"], 6)
        or not np.isfinite(z).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("Incomplete atom dump")
    return z[:, :, :3].copy(), z[:, :, 3:].copy(), t, elapsed
