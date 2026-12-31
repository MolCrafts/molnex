"""Read back each native projection and compare with exact intramolecular derivatives."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from intra_scale import plan, variant
from native_torsion import contract, reference
from torsion_scan import audit, deck
from torsion_scan import common as c


def peak(x):
    return float(np.max(np.abs(x)))


def thermo(work, scale, count):
    log = work / "log.lammps"
    text = " ".join(log.read_text().split())
    mode = "mpole/rspace polar/rspace bond dihedral"
    v = "0.5"
    s = re.search(r"multipole: cut 14 aewald 0 mscale 0 0 ([^ ]+) 1", text)
    c.require(s and float(s[1]) == scale, "Mismatch in multipole scaling")
    q = s[1]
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


def inputs(src, folder, stamp, code, systems, name, branch, s, fit):
    work = folder / "engine"
    state = c.read(work / "status.json", stamp)
    inp = folder / "input"
    meta = c.read(inp / "case.json", state["case"])
    p = c.read(inp / "parameters.json", meta["parameters"])
    index = c.read(src / "inference.json")
    h = c.read(src / "deck.json", index["deck"])
    p0 = c.read(src / "parameters.json", h["parameters"])
    keys, x, cross = variant.aggregate(systems, name, fit)
    profile = "P0" if branch == "P0" else "P2"
    req = deck.settings(systems[keys[0]], name, profile)
    c.require(
        c.read(src / "request.json") == req
        and all(c.digest(src / k) == v for k, v in h["files"].items())
        and p0["permanent_rank"] == req["permanent_rank"]
        and p0["polarization"] == req["polarization"]
        and p0["penetration"]
        and p0["scale14"] == variant.export.topology.SCALED
        and index["graphs"] == 1
        and index["copies"] == 2
        and index["graph_calls_per_step"] == 0
        and meta["source"] == c.digest(variant.__file__)
        and meta["parent"] == index["deck"]
        and meta["profile"] == branch
        and meta["scale"] == s
        and meta["design"] == (plan.PREVIOUS if fit else variant.TEST)
        and meta["spec"] == plan.SPEC
        and meta["fit"] == fit
        and meta["network_calls_per_frame"] == 0
        and meta["scans"] == keys
        and meta["frames"] == len(x)
        and meta["min_cross_A"] == cross
        and meta["curve_error"] < 1e-10
        and state["driver"] == code
        and state["molpy"] == "0.20.1"
        and state["engine"] == contract.SERIAL
        and set(meta["files"]) == set(deck.SCAN_FILES)
        and all(c.digest(work / k) == c.digest(inp / k) == v for k, v in meta["files"].items())
        and set(state["outputs"]) == {"log.lammps", "frames.dump"}
        and all(c.digest(work / k) == v for k, v in state["outputs"].items())
        and c.digest(work / "system.data") == h["files"]["system.data"]
        and (work / "system.in").read_text() == deck.schedule((src / "system.in").read_text())
        and (work / "system.prm").read_text()
        == variant.export.unique(
            (src / "system.prm").read_text(),
            f"mpole-14-scale {plan.BASE:.17g}\n",
            f"mpole-14-scale {s:.17g}\n",
        )
        and (s != plan.BASE or c.digest(work / "system.table") == h["files"]["system.table"])
        and p
        == dict(
            p0,
            scale14=dict(p0["scale14"], permanent_and_penetration=s),
            intra_scaling_spec=plan.SPEC,
        ),
        "Changed sites, interactions or observation",
    )
    return work, p, keys, x, meta


def series(src, folder, stamp, code, systems, name, branch, s, fit):
    work, p, keys, x, meta = inputs(src, folder, stamp, code, systems, name, branch, s, fit)
    t = thermo(work, s, len(x))
    f = audit.forces(work, p, x)
    n = x.shape[1] // 2
    check = dict(
        energy=0.0,
        force=0.0,
        component=0.0,
        cross_A=meta["min_cross_A"],
        curve_error=meta["curve_error"],
        induction=peak(t[:, 8]) / 2,
        net=peak(np.linalg.norm(f[:, :n].sum(1), axis=1)),
    )
    for i, xyz in enumerate(x):
        e, g, *_ = reference.internal(p, xyz, True)
        check["energy"] = max(check["energy"], abs(float(t[i, 1] - e.sum())) / 2)
        check["force"] = max(check["force"], peak(f[i] - g))
        check["component"] = max(check["component"], peak(t[i, [7, 3, 9, 10, 11]] - e) / 2)
    c.require(
        max(check["energy"], check["component"]) < 0.0002
        and check["force"] < 0.001
        and check["net"] < 0.002,
        ("Native parity", folder, check),
    )
    data = {}
    i = 0
    for k in keys:
        info = systems[k]
        count = len(info["xyz"])
        segment = slice(i, i + count)
        u = t[segment, 1] / 2
        g = f[segment, :n]
        torque = plan.project(info, info["xyz"], g)
        fd = None if k == "ethanol-map" else c.diff(u, torque[:, 0])
        c.require(fd is None or fd < 0.01, ("Directional derivative", k, fd))
        data[k] = dict(
            energy=u.tolist(),
            force=g.tolist(),
            torque=torque.tolist(),
            projection=fd,
            layers=(t[segment][:, [7, 3, 9, 10, 11]] / 2).tolist(),
        )
        i += count
    c.require(i == len(x), "Wrong length")
    print(name, branch, check, flush=True)
    return dict(checks=check, cases=data, parent=meta["parent"], scale=s)


def verify(a):
    torch.set_num_threads(1)
    fit = a.selection is None
    h = c.read(a.folder / "summary.json", a.stamp)
    c.require(
        h["source"] == c.digest(variant.__file__)
        and h["driver"] == c.digest(a.driver)
        and h["fit"] == fit
        and h["spec"] == plan.SPEC == c.digest(a.root / "evidence/spec.md")
        and h["design"] == (plan.PREVIOUS if fit else variant.TEST)
        and h["selection"] == a.selection
        and set(h["records"]) == set(plan.cases(fit)),
        "Wrong native observations",
    )
    if fit:
        systems, _ = plan.load_dev(a.previous)
        scales = dict(base=plan.BASE, zero=0.0, one=1.0)
    else:
        systems = plan.test_data(a.root, variant.TEST)
        scales = dict(
            base=plan.BASE,
            fit=c.read(a.root / "records/fit.json", a.selection)["s"],
            half=0.5,
            P0=plan.BASE,
        )
    all_cases = {}
    for key in plan.cases(fit):
        name, b = key.split("-")
        profile = "P0" if b == "P0" else "P2"
        src = (a.archive if fit else a.folder / "templates") / (name + "-" + profile)
        if fit:
            src = src / "periodic"
        all_cases[key] = series(
            src, a.folder / key, h["records"][key], h["driver"], systems, name, b, scales[b], fit
        )
        if profile == "P2":
            c.require(
                all_cases[key]["parent"] == all_cases[name + "-base"]["parent"], "Multiple P2 calls"
            )
    out = "native-fit" if fit else "native-test"
    print(
        c.save(
            a.root / ("records/" + out + ".json"),
            dict(
                spec=plan.SPEC,
                design=h["design"],
                run=a.stamp,
                source=c.digest(__file__),
                selection=a.selection,
                records=all_cases,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "previous", "archive", "folder", "driver"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    p.add_argument("--selection")
    verify(p.parse_args())
