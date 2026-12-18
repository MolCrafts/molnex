"""Verify native proper energies and all atom gradients against the same unmodified P2 model."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from bond_harmonics import export, head, inputs
from intra_scale import audit as old
from intra_scale import plan, variant
from native_torsion import contract
from torsion_scan import audit
from torsion_scan import common as c


def input_check(folder, row, weights, mode, ticket, driver):
    src, dst, work = row["source"], folder / "input", folder / "engine"
    rec = c.read(work / "status.json", ticket)
    p = c.read(dst / "case.json", rec["case"])
    params = c.read(dst / "parameters.json", p["parameters"])
    cfg = {k: v for k, v in params.items() if k != "torsion_residual"}
    extra = params["torsion_residual"]
    c.require(
        rec["driver"] == driver
        and rec["molpy"] == mp.__version__
        and rec["engine"] == contract.SERIAL
        and rec["outputs"] == {k: c.digest(work / k) for k in ("log.lammps", "frames.dump")}
        and p
        == dict(
            row["meta"],
            spec=inputs.SPEC,
            source=c.digest(export.__file__),
            head=export.FIT,
            profile=mode,
            parent=row["ticket"],
            parameters=p["parameters"],
            files=p["files"],
        )
        and set(p["files"]) == inputs.FILES
        and not p["network_calls_per_frame"]
        and all(c.digest(dst / k) == c.digest(work / k) == v for k, v in p["files"].items())
        and all(
            v == row["meta"]["files"][k]
            for k, v in p["files"].items()
            if k not in {"system.in", "system.data"}
        )
        and extra["style"] == "multi/harmonic"
        and extra["mode"] == mode
        and extra["spec"] == inputs.SPEC
        and extra["head"] == export.FIT
        and cfg == row["params"],
        "Changed topology, potential, motion or engine",
    )
    data, program, terms = export.rewrite(
        cfg, (src / "system.data").read_text(), (src / "system.in").read_text(), weights
    )
    c.require(
        data == (dst / "system.data").read_text()
        and program == (dst / "system.in").read_text()
        and extra["terms"] == terms,
        "Mismatch in generated coefficients",
    )
    return work


def series(folder, row, weights, mode, ticket, driver, systems, name, fit):
    work = input_check(folder, row, weights, mode, ticket, driver)
    keys, x, cross = variant.aggregate(systems, name, fit)
    c.require(keys == row["meta"]["scans"] and cross == row["meta"]["min_cross_A"], "Wrong cases")
    t = old.thermo(work, plan.BASE, len(x))
    f = audit.forces(work, row["params"], x)
    n = x.shape[1] // 2
    errors = []
    scores = {}
    j = 0
    for key in keys:
        info = systems[key]
        xyz = np.asarray(info["xyz"])
        b = row["base"][key]
        e, df = head.predict(xyz, row["spec"], weights)
        sl = slice(j, j + len(e))
        j += len(e)
        energies = t[sl, 1] / 2
        forces = f[sl, :n]
        layers = t[sl][:, [7, 3, 9, 10, 11]] / 2
        tau = plan.project(info, xyz, forces)
        fd = None if key == "ethanol-map" else c.diff(energies, tau[:, 0])
        peak = old.peak
        peaks = dict(
            energy=peak(energies - b["energy"] - e),
            force=peak(forces - b["force"] - df),
            original=peak(layers[:, :4] - np.asarray(b["layers"])[:, :4]),
            proper=peak(layers[:, 4] - np.asarray(b["layers"])[:, 4] - e),
            net=peak(np.linalg.norm(forces.sum(1), axis=1)),
            torque=peak(tau - b["torque"] - plan.project(info, xyz, df)),
        )
        c.require(
            max(peaks["energy"], peaks["proper"]) < 2.0e-4
            and peaks["original"] < 1.0e-9
            and peaks["force"] < 1.0e-3
            and peaks["net"] < 0.002
            and peaks["torque"] < 1.0e-3
            and (fd is None or fd < 0.01),
            ("Torsion parity", key, peaks, fd),
        )
        errors.append(peaks)
        scores[key] = dict(energy=energies.tolist(), torque=tau.tolist(), projection=fd)
    c.require(j == len(x), "Missing output")
    return scores, {k: max(x[k] for x in errors) for k in errors[0]}


def verify(a):
    torch.set_num_threads(1)
    inputs.verify(a.root)
    heads = {k: export.readout(a.root / "records/fit.json", k) for k in head.MODES}
    scores = {}
    checks = {}
    driver = c.digest(a.driver)
    for fit, part, pin in ((True, "fit", a.train), (False, "test", a.test)):
        systems, graphs = inputs.bundle(a.previous, a.existing, a.staged, fit)
        path = a.folder / part
        h = c.read(path / "summary.json", pin)
        names = set(graphs) if not a.pilot else {"ethanol"}
        c.require(
            h["fit"] is fit
            and h["driver"] == driver
            and h["sources"] == inputs.sources()
            and h["head"] == export.FIT
            and h["pilot"] == a.pilot
            and set(h["records"]) == {n + "-" + k for n in names for k in head.MODES},
            "Changed native suite",
        )
        scores[part] = {}
        for mode, weights in heads.items():
            rows = {}
            for n in sorted(names):
                code = n + "-" + mode
                results, err = series(
                    path / code,
                    graphs[n],
                    weights,
                    mode,
                    h["records"][code],
                    driver,
                    systems,
                    n,
                    fit,
                )
                checks[part + "-" + code] = err
                rows.update(results)
            scores[part][mode] = rows
        count = sum(len(v["energy"]) for v in scores[part]["multiple"].values())
        c.require(
            count == ((52 if fit else 148) if a.pilot else (130 if fit else 356)),
            "Incomplete profile",
        )
        print(part, count, flush=True)
    maxima = {k: max(r[k] for r in checks.values()) for k in next(iter(checks.values()))}
    print(maxima)
    data = dict(
        sources=inputs.sources(),
        head=export.FIT,
        driver=driver,
        audit=c.digest(__file__),
        export=c.digest(export.__file__),
        native=[a.train, a.test],
        maxima=maxima,
        scores=scores,
        checks=checks,
        pilot=a.pilot,
    )
    dst = "pilot.json" if a.pilot else "predictions.json"
    c.require(a.pilot or not (a.existing / "records/scores.json").exists(), "Scores already opened")
    print(c.save(a.root / "evidence" / dst, data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "existing", "staged", "folder", "driver"):
        p.add_argument(name, type=Path)
    p.add_argument("train")
    p.add_argument("test")
    p.add_argument("--pilot")
    verify(p.parse_args())
