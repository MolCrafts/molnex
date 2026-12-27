"""Read native output, including neighbor list assignments and the applied 1–4 scales."""

from __future__ import annotations

import re

import molpy as mp
import numpy as np

from native_torsion import topology


def statuses(text, deck):
    scaled = deck["scale14"] == topology.SCALED
    v = "0.5" if scaled else "0"
    m = "0.8333333333333334" if scaled else "0"
    grid, order = deck["mesh"]
    active = deck["pewald_alpha"] is not None
    n = deck["molecules"]
    mesh = f"bsorder {order} FFT {grid} {grid} {grid}"
    normalized = " ".join(text.split())
    flags = [
        "LAMMPS (22 Jul 2025 - Update 4)",
        "include mpole " + ("polar " if active else "") + "bond dihedral",
        f"AMOEBA group count: {n} AMOEBA",
        f"special bond factors lj: 0 0 {v} special bond factors coul: 0.5 0.5 0.5",
        f"multipole: cut 12 aewald 0.36 {mesh}",
        f"mscale 0 0 {m} 1",
        "pscale 0 0 0 1 piscale 0 0 0 0 wscale 1 1 1 1 d/u scale 0 1",
        "bond_style harmonic angle_style harmonic dihedral_style harmonic",
        "fix advance all nve",
        "Dangerous builds = 0",
        "Total wall time:",
    ]
    if scaled:
        flags.extend(
            ["(4) pair table, perpetual, copy from (2)", "(5) pair table, perpetual, copy from (3)"]
        )
        flags.extend(
            f"pair_modify pair table {i} special lj 0.0 0.0 {k}"
            for i, k in enumerate(("1.0", "1.0", "0.0", "0.0"), 1)
        )
    missing = [k for k in flags if k not in normalized]
    if (
        missing
        or text.count("pair table, perpetual, skip from (1)") != 2
        or text.count("pair table, perpetual,") != (4 if scaled else 2)
        or (f"polar: cut 12 aewald 0.37 {mesh}" in normalized) != active
        or deck["ewald_alpha"] != 0.36
        or active
        and deck["pewald_alpha"] != 0.37
        or "WARNING:" in text
        or "ERROR:" in text
        or "rigid/" in text
    ):
        raise ValueError(("Wrong native model, scaling or PME settings", missing))
    (elapsed,) = re.findall(r"Loop time of (\S+) on 1 procs", text)
    return float(elapsed)


def frames(work, deck, params):
    elapsed = statuses((work / "log.lammps").read_text(), deck)
    log = mp.io.read_lammps_log(work / "log.lammps")
    (run,) = log.runs
    thermo = run.thermo
    cols = (
        "Step PotEng E_coul E_vdwl E_mol KinEng TotEng c_parts[4] c_parts[5] E_bond E_angle E_dihed"
    ).split()
    if thermo.columns != cols or log.warnings:
        raise ValueError("Unexpected thermo output")
    t = thermo.rows
    steps = np.arange(0, deck["steps"] + 1, deck["save_every"])
    np.testing.assert_array_equal(steps, t[:, 0])
    for a, b in ((1, (2, 3, 4)), (2, (7, 8)), (6, (1, 5)), (4, (9, 10, 11))):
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
