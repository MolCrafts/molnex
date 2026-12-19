"""Check native snapshots against tensor derivatives, then project forces onto each torsion."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from native_torsion import contract, reference
from torsion_scan import common as c
from torsion_scan import deck


def peak(x):
    return float(np.max(np.abs(x)))


def thermo(work, profile, count):
    log = work / "log.lammps"
    text = " ".join(log.read_text().split())
    active = profile.startswith("P") or profile == "off14"
    off = profile == "off14"
    mode = "mpole/rspace " + ("polar/rspace " if active else "") + "bond dihedral"
    q = "0" if off else "0.8333333333333334"
    v = "0" if off else "0.5"
    flags = [
        "LAMMPS (22 Jul 2025 - Update 4)",
        "boundary f f f",
        "AMOEBA group count: 2",
        f"multipole: cut 14 aewald 0 mscale 0 0 {q} 1",
        "amoeba include " + mode,
        f"special bond factors lj: 0 0 {v} special bond factors coul: 0.5 0.5 0.5",
        "pscale 0 0 0 1 piscale 0 0 0 0 wscale 1 1 1 1 d/u scale 0 1",
        "rerun poses.dump dump x y z box no",
        "Total wall time:",
    ]
    missing = [k for k in flags if k not in text]
    c.require(
        not missing and "WARNING:" not in text and "ERROR:" not in text,
        ("Invalid nonperiodic setup", missing),
    )
    h = mp.io.read_lammps_log(log)
    (run,) = h.runs
    t = run.thermo.rows
    cols = (
        "Step PotEng E_coul E_vdwl E_mol KinEng TotEng c_parts[4] c_parts[5] E_bond E_angle E_dihed"
    ).split()
    c.require(
        not h.warnings
        and run.thermo.columns == cols
        and t.shape == (count, 12)
        and np.isfinite(t).all(),
        "Incomplete native data",
    )
    np.testing.assert_array_equal(t[:, 0], np.arange(count))
    for i, terms in ((1, [2, 3, 4]), (2, [7, 8]), (6, [1, 5]), (4, [9, 10, 11])):
        np.testing.assert_allclose(t[:, i], t[:, terms].sum(1), rtol=0, atol=1.0e-10)
    c.require(
        peak(t[:, 8]) < 1.0e-10 and peak(t[:, 5]) == 0.0,
        "Unexpected direct induction or velocities",
    )
    return t


def forces(work, p, x):
    ids = []
    for inst in p["instances"]:
        c.require(inst["start_id"] == len(ids) + 1, "Atom mapping")
        template = p["templates"][inst["name"]]
        for typ, q in zip(template["type_id"], template["q"], strict=True):
            ids.append((len(ids) + 1, inst["molecule"], typ, q))
    keys = ["id", "mol_id", "type_id", "charge", "xu", "yu", "zu", "fx", "fy", "fz"]
    f = []
    with mp.io.lammps.LammpsDumpReader(work / "frames.dump") as frames:
        for i, (frame, y) in enumerate(zip(frames, x, strict=True)):
            c.require(
                frame.meta["timestep"] == i and frame["atoms"].keys() == keys,
                "Missing columns or steps",
            )
            z = np.column_stack([frame["atoms"][k] for k in keys])
            np.testing.assert_allclose(z[:, :4], ids, atol=1e-11, rtol=0)
            np.testing.assert_allclose(z[:, 4:7], y, atol=1e-11, rtol=0)
            f.append(z[:, 7:])
    f = np.array(f)
    n = len(ids) // 2
    c.require(
        f.shape == x.shape and np.isfinite(f).all() and len(p["instances"]) == 2,
        "Incomplete reference",
    )
    np.testing.assert_allclose(f[:, :n], f[:, n:], atol=1e-9, rtol=0)
    return f


def host(p, xyz):
    x = torch.tensor(xyz, dtype=torch.double, requires_grad=True)
    bonded, *_ = reference.flex.energy(p, x)
    proper, _ = reference.angles(p, x)
    e = bonded.sum() + proper
    f = -torch.autograd.grad(e, x)[0]
    return float(e.detach()), f.detach().numpy()


def inputs(folder, driver, stamp, systems, name, profile):
    work = folder / "engine"
    state = c.read(work / "status.json", stamp)
    src = folder / "input"
    meta = c.read(src / "case.json", state["case"])
    label, x, cross = deck.poses(systems, name)
    periodic = folder / "periodic"
    h = c.read(periodic / "deck.json", meta["deck"])
    p = c.read(periodic / "parameters.json", h["parameters"])
    req = deck.settings(systems[label[0]], name, profile)
    c.require(
        meta["geometry"] == deck.GEOMETRY
        and meta["profile"] == profile
        and meta["name"] == name
        and meta["min_cross_A"] == cross
        and meta["spec"] == c.SPEC
        and meta["source"] == c.digest(deck.__file__)
        and meta["scans"] == label
        and meta["frames"] == len(x)
        and not meta["network_calls_per_frame"]
        and set(meta["files"]) == set(deck.SCAN_FILES)
        and c.digest(driver) == state["driver"]
        and state["engine"] == contract.SERIAL
        and state["molpy"] == "0.20.1"
        and all(c.digest(work / k) == v for k, v in state["outputs"].items())
        and all(c.digest(src / k) == c.digest(work / k) == v for k, v in meta["files"].items())
        and all(c.digest(periodic / k) == v for k, v in h["files"].items())
        and (work / "system.in").read_text() == deck.schedule((periodic / "system.in").read_text())
        and all(
            c.digest(periodic / k) == meta["files"][k]
            for k in ("system.data", "system.table", "system.prm")
        ),
        "Inconsistent native provenance",
    )
    c.require(
        all(p[k] == req[k] for k in ("permanent_rank", "scale14", "polarization", "harmonic"))
        and p["penetration"]
        and p["extension"] == contract.export.SPEC,
        "Changed torsion inputs",
    )
    return p, label, x


def profile_data(folder, driver, stamp, systems, name, profile):
    p, keys, x = inputs(folder, driver, stamp, systems, name, profile)
    work = folder / "engine"
    t = thermo(work, profile, len(x))
    f = forces(work, p, x)
    n = x.shape[1] // 2
    ehost, ghost = [], []
    checks = dict(
        energy=0.0,
        components=0.0,
        force=0.0,
        net=0.0,
        induction=peak(t[:, 8]) / 2,
        copies=peak(f[:, :n] - f[:, n:]),
    )
    for i, y in enumerate(x):
        energy, grad, *_ = reference.internal(p, y, True)
        eb, gb = host(p, y)
        ehost.append(eb / 2)
        ghost.append(gb[:n])
        checks["energy"] = max(checks["energy"], abs(float(t[i, 1] - energy.sum())) / 2)
        checks["components"] = max(
            checks["components"],
            peak(t[i, [7, 3, 9, 10, 11]] - energy) / 2,
            abs(float(t[i, 4] - eb)) / 2,
        )
        checks["force"] = max(checks["force"], peak(f[i] - grad))
        checks["net"] = max(checks["net"], float(np.linalg.norm(f[i, :n].sum(0))))
    c.require(
        max(checks["energy"], checks["components"]) < 0.0002
        and checks["force"] < 0.001
        and checks["net"] < 0.002,
        ("Direct intramolecular check failed", checks),
    )
    records = {}
    for j, key in enumerate(keys):
        info = systems[key]
        r = slice(26 * j, 26 * j + 26)
        g = f[r, :n]
        e = t[r, 1] / 2
        torque = c.project(info, info["xyz"], g)
        error = c.diff(e, torque)
        h = c.project(info, info["xyz"], np.array(ghost)[r])
        dhi = c.diff(np.array(ehost)[r], h)
        c.require(max(error, dhi) < 0.01, ("Directional check", error, dhi))
        u = t[r][:, [7, 3, 9, 10, 11]] / 2
        records[key] = dict(
            energy=e.tolist(),
            force=g.tolist(),
            torque=torque.tolist(),
            projection=error,
            layers=u.tolist(),
            host=dict(
                energy=ehost[r],
                force=np.array(ghost)[r].tolist(),
                torque=h.tolist(),
                projection=dhi,
            ),
        )
    print(
        name, profile, checks, "torsion", max(q["projection"] for q in records.values()), flush=True
    )
    return dict(checks=checks, cases=records)


def verify(a):
    torch.set_num_threads(1)
    systems = c.design(a.root, deck.GEOMETRY)["systems"]
    h = c.read(a.folder / "summary.json", a.stamp)
    c.require(
        h["design"] == deck.GEOMETRY
        and h["driver"] == c.digest(a.driver)
        and h["source"] == c.digest(deck.__file__),
        "Changed code",
    )
    names = ("ethanol",) if a.pilot else tuple(contract.fixtures.ORGANIC)
    profiles = ("P2", "S2", "off14") if a.pilot else deck.PROFILES
    c.require(
        set(h["records"]) == {f"{name}-{profile}" for name in names for profile in profiles},
        "Wrong native cases",
    )
    records = {}
    for name in names:
        for profile in profiles:
            label = f"{name}-{profile}"
            row = profile_data(
                a.folder / label, a.driver, h["records"][label], systems, name, profile
            )
            if profile != "P2":
                base = records[name + "-P2"]["cases"]
                for key, value in row["cases"].items():
                    c.require(
                        value["host"] == base[key]["host"], "Host parameters vary with profile"
                    )
            records[label] = row
    if not a.pilot:
        pilot = c.read(a.root / "records/validation.json", a.approval)
        c.require(
            pilot["code"] == c.digest(__file__)
            and pilot["geometry"] == deck.GEOMETRY
            and pilot["pilot"]
            and all(records[k] == v for k, v in pilot["records"].items()),
            "Pilot mismatch",
        )
    report = dict(
        pilot=a.pilot, code=c.digest(__file__), geometry=deck.GEOMETRY, run=a.stamp, records=records
    )
    print(c.save(a.root / "records" / ("validation.json" if a.pilot else "native.json"), report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "driver"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--pilot", action="store_true")
    m.add_argument("--approval")
    verify(p.parse_args())
