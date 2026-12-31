"""Verify a single reusable export across the two directional grids, via MolPy and LAMMPS."""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import native_angle_release as release
import native_byteff_scans as byteff
import native_rerun
import native_scan_panel
from angular_profile import samples
from native_scans import table
from native_short_range import frames
from nonbonded.identity import digest, read, save
from rank_cluster import export, validation


def sources():
    return dict(
        runner=digest(Path(__file__)),
        samples=digest(Path(samples.__file__)),
        angle=digest(Path(release.__file__)),
        pair=digest(Path(byteff.__file__)),
        probe=native_scan_panel.sources(),
        molpy=mp.__version__,
    )


def peak(x):
    return float(np.max(np.abs(x)))


def reference(row, x, source, dst, engine):
    name = row["key"]
    ref = source["records"][name]
    if ref["role"] != row["role"] or ref["identity"] != row["identity"]:
        raise ValueError("ByteFF identity mismatch")
    truth = np.asarray(ref["values"])
    if truth.shape != (len(x), 4) or not np.isfinite(truth).all():
        raise ValueError("Wrong reference shape")
    work = dst / "ff26"
    src = work / "input"
    src.mkdir(parents=True)
    byteff.build(src, row, source["tables"], x[:10])
    (src / "poses.dump").write_text(table.dump(x, table.bounds((src / "system.data").read_text())))
    files = {n: digest(src / n) for n in byteff.FILES}
    text, outputs = release.engine_case(engine, src, work / "engine", files, len(x))
    observed, f, t = frames(work / "engine/frames.dump", text, len(row["z"]), len(x) - 1, False)
    np.testing.assert_allclose(x, observed, atol=1e-10, rtol=0)
    error = dict(
        energy=peak(t[:, 1] - truth[:, 0]),
        force=peak(f[:, row["n"] :].sum(1) - truth[:, 1:]),
        net=peak(f.sum(1)),
    )
    if max(error.values()) >= 1e-5 or error["net"] >= 1e-8:
        raise ValueError(("ByteFF disagreement", error))
    data = work / "observed.npz"
    np.savez(data, x=observed, f=f, thermo=t, energy=t[:, 1])
    return dict(
        values=t[:, 1].tolist(), inputs=files, outputs=outputs, error=error, arrays=digest(data)
    )


def primary(row, x, previous, index, folder, engine):
    name = row["key"] + "-p2"
    old = index["records"][name]
    src = previous / name
    if not old["passed"] or old["role"] != row["role"] or old["identity"] != row["identity"]:
        raise ValueError("Unverified P2 scan")
    legacy = read(src / "scan/scan.json", old["scan"])
    if (
        digest(src / "observed.npz") != old["arrays"]
        or digest(src / "first/inference.json") != legacy["source"]
    ):
        raise ValueError("Unverified P2 parameters")
    work = folder / "p2"
    work.mkdir()
    shutil.copytree(src / "first", work / "first")
    scan = work / "scan"
    h = table.prepare(work / "first", scan, x)
    plan = read(scan / "scan.json", h)
    if (
        plan["source"] != legacy["source"]
        or plan["network_calls_per_frame"] != 0
        or not plan["amoeba"]
        or any(plan["files"][k] != sig for k, sig in legacy["files"].items() if k != "poses.dump")
    ):
        raise ValueError("Changed P2 table")
    text, outputs = release.engine_case(engine, scan, work / "engine", plan["files"], len(x))
    params, observed, f, t, en = native_rerun.reload(work, plan, text)
    np.testing.assert_allclose(x, observed, atol=1e-10, rtol=0)
    if export.reference_zero(params) != params["interaction"]:
        raise ValueError("Different self energy")
    with np.load(src / "observed.npz", allow_pickle=False) as archive:
        np.testing.assert_allclose(observed[:10], archive["x"], rtol=0, atol=1e-10)
        common = dict(
            energy=peak(en[:10] - archive["energy"]),
            force=peak(f[:10] - archive["f"]),
            terms=peak(t[:10, 1:] - archive["thermo"][:, 1:]),
        )
    if max(common.values()) > 1e-5:
        raise ValueError(("Changed engine behavior", common))
    checks = [
        validation.compare(params, observed[i : i + 1], f[i : i + 1], t[i : i + 1], 0)
        for i in range(len(x))
    ]
    if any(v["checked"] != 1 for v in checks):
        raise ValueError("Missing force check")
    maxima = {k: max(v["maximum"][k] for v in checks) for k in validation.LIMITS}
    data = work / "observed.npz"
    np.savez(data, x=observed, f=f, thermo=t, energy=en)
    return dict(
        scan=h,
        outputs=outputs,
        arrays=digest(data),
        checks=save(work / "checks.json", checks),
        maximum=maxima,
        common=common,
        values=en.tolist(),
        parameters=digest(work / "first/parameters.json"),
    )


def check_config(engine):
    src = sources()
    if (
        digest(engine) != samples.ENGINE
        or src["molpy"] != "0.20.1"
        or src["angle"] != "0926c24017bc5a6dde8f6dea4021061fc364cb40e050ba3e9492ca96e2f9369b"
        or src["pair"] != "9bfbc35b972e74124397fa392a3982ce1ba601421bd2a1007ac48d6b21273170"
    ):
        raise ValueError("Incorrect engine or source")
    return src


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    code = check_config(a.engine)
    _, rows = samples.join(a.root, a.base, a.permit)
    hidden = a.phase == "confirm"
    if hidden != bool(a.permit):
        raise ValueError("Unexpected split")
    if a.phase == "pilot":
        rows = [v for v in rows if v["pilot"] and v["role"] == "fit"]
        if len(rows) != 4 or a.pilot:
            raise ValueError("Wrong pilot")
    else:
        if not a.pilot:
            raise ValueError("Missing pilot")
        pilot = read(a.root / "evidence/native-pilot.json", a.pilot)
        if (
            not pilot["passed"]
            or pilot["source"] != code
            or pilot["phase"] != "pilot"
            or len(pilot["records"]) != 4
        ):
            raise ValueError("Invalid pilot")
    if hidden:
        permit = read(a.root / "evidence/open.json", a.permit)
        if permit["programs"]["native"] != code["runner"] or not a.link:
            raise ValueError("Unsealed comparison")
    elif a.link or a.external != "186a315dccccd75781d57bd32b36f94e2c0c370da0492acd5cb2ad0cb772ee38":
        raise ValueError("Wrong development source")
    old = read(a.previous / "index.json", a.link if hidden else samples.OLD)
    ext = read(
        a.root / ("records/ff26-confirm.json" if hidden else "records/ff26.json"), a.external
    )
    if (
        ext["design"] != samples.DESIGN
        or ext["spec"] != samples.NATIVE
        or ext["permit"] != a.permit
        or ext["program"] != "83b50083d0e7ff5a7b28e17c7c48f009c7a7dc6de7e228c9c16168b7ee90d1e0"
        or old["failures"]
        or old["design"] != table.DESIGN
    ):
        raise ValueError("Wrong input")
    if not hidden:
        earlier = read(a.control / "records/ff26.json", samples.PREVIOUS)
        for row in rows:
            k = row["key"]
            np.testing.assert_allclose(
                ext["records"][k]["values"][:10], earlier["records"][k]["values"], atol=1e-5, rtol=0
            )
    a.output.mkdir()
    report = {}
    for r in rows:
        name = r["key"]
        work = a.output / name
        work.mkdir()
        x = samples.verify(r, r["triplet"])
        ref = reference(r, x, ext, work, a.engine)
        p = primary(r, x, a.previous, old, work, a.engine)
        report[name] = dict(
            identity=r["identity"], role=r["role"], triplet=r["triplet"], n=r["n"], ff26=ref, p2=p
        )
        print(
            name,
            len(x),
            max(p["common"].values()),
            ref["error"]["energy"],
            round(time.monotonic() - start, 2),
            flush=True,
        )
    if sources() != code or len(report) != len(rows):
        raise ValueError("Incomplete calculation")
    out = dict(
        source=code,
        engine=samples.ENGINE,
        phase=a.phase,
        protocol=samples.NATIVE,
        external=a.external,
        permit=a.permit,
        link=a.link or samples.OLD,
        pilot=a.pilot,
        records=report,
        passed=True,
    )
    h = save(a.output / "index.json", out)
    print(h, flush=True)
    if a.phase != "confirm":
        dest = a.root / "evidence" / ("native-" + a.phase + ".json")
        if dest.exists() or save(dest, out) != h:
            raise ValueError("Existing report or inconsistent records")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "control", "previous", "engine", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("phase", choices=("pilot", "development", "confirm"))
    p.add_argument("external")
    p.add_argument("--pilot")
    p.add_argument("--permit")
    p.add_argument("--link")
    run(p.parse_args())
