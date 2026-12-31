"""Inspect LAMMPS logs and atom dumps, without performing any integration."""

from __future__ import annotations

import re

import molpy as mp
import numpy as np

from polar_box import export, reference

CRITERIA = "04ec1b5c8e962bdf3434ac8e98356ca33d15e9e1017ae0ff519f16a698599159"
CALIBRATION = "11686c84d6df23969f665e08a12c25bdff99814b606a1bb68e9f371d41b2e54b"
ENERGY = 2e-4
FORCE = 5e-4


def peak(x):
    return float(np.max(np.abs(x)))


def statuses(text, deck):
    scale = [float(v) for v in re.findall(r"(?:multipole|polar): cut 12 aewald (\S+)", text)]
    expected = [export.ALPHA, export.POLAR_ALPHA]
    n = deck["molecules"]
    normalized = " ".join(text.split())
    if (
        not text.startswith("LAMMPS (22 Jul 2025 - Update 4)")
        or "WARNING:" in text
        or "ERROR:" in text
        or f"AMOEBA group count: {n} AMOEBA" not in normalized
        or "special bond factors lj: 0 0 0 special bond factors coul: 0.5 0.5 0.5"
        not in normalized
        or text.count("pair table, perpetual, skip from (1)") != 2
        or "pscale 0 0 0 1 piscale 0 0 0 0 wscale 1 1 1 1 d/u scale 0 1" not in normalized
        or text.count("bsorder 8 FFT 64 64 64") != 2
        or scale != expected
        or scale[0] == scale[1]
        or [deck["ewald_alpha"], deck["pewald_alpha"]] != scale
    ):
        raise ValueError("Wrong AMOEBA groups, mesh, or special-neighbor masks")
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


def compare(deck, params, req, observations, verify):
    x, f, t, elapsed = observations
    _, items = export.decode(req)
    expect = np.concatenate([xyz.reshape(-1, 3) for _, xyz in items.values()])
    np.testing.assert_allclose(x[0], expect, atol=1e-10, rtol=0.0)
    rigid = 0.0
    for inst in params["instances"]:
        i = inst["start_id"] - 1
        r = x[:, i : i + len(params["templates"][inst["name"]]["z"])]
        d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(r, r)
        rigid = max(rigid, peak(d - d[0]))
    y, force, checks = reference.audit(params, x, verify=verify)
    errors = dict(
        zip(
            ("permanent", "mutual", "short"),
            np.max(abs(t[:, [7, 8, 3]] - y), axis=0).tolist(),
            strict=True,
        )
    )
    errors["potential"] = peak(y.sum(1) - t[:, 1])
    largest = peak(force - f)
    net = peak(f.sum(1))
    drift = peak(t[:, 6] - t[0, 6]) / deck["molecules"]
    good = (
        max(errors.values()) < ENERGY
        and largest < FORCE
        and rigid < 1.0e-7
        and drift < 1.0e-3
        and net < 2.0e-3
    )
    out = dict(
        passed=good,
        checks=checks,
        energies=errors,
        force=largest,
        net=net,
        drift_per_molecule=drift,
        rigid_A=rigid,
        samples=len(t),
        steps=deck["steps"],
        loop_s=elapsed,
        atoms=deck["atoms"],
        templates=len(items),
        copies=deck["molecules"],
    )
    arrays = dict(x=x, f=f, thermo=t, reference_energy=y, reference_force=force)
    return out, arrays


def sensitivity(base, other, side, delta, order):
    indices = np.asarray(order)
    a, b = base["x"][0, indices] + delta, other["x"][0]
    v = (a - b) / side
    np.testing.assert_allclose(v, np.rint(v), atol=1e-11, rtol=0.0)
    energy = peak(base["thermo"][0, [1, 3, 7, 8]] - other["thermo"][0, [1, 3, 7, 8]])
    force = peak(base["f"][0, indices] - other["f"][0])
    return dict(passed=energy < ENERGY and force < FORCE, energy=energy, force=force)
