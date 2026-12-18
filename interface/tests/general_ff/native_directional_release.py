"""Verify frozen 55A scans and on/off rigid trajectories with official LAMMPS."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

import native_directional as overlay
import native_rerun
from directional_fit import freeze, native
from directional_release import attach55 as api
from directional_release import inputs
from native_angle_release import engine_case
from native_short_range import frames
from nonbonded.identity import digest, read, save
from rank_cluster import validation

ENGINE = "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910"
CLEAN = "0019e8fe8fd64917917aa4996912c48b7da63aa400e81d1a7ae90766b55bc517"
FIXTURES = "6255dcb817b2d40679b65ed48067a5584524126b501f3b856fecda0e527d8c41"
MODES = ("off", "55A")


def validate(params, coords, f, thermo, ids, coeff, mode):
    ref, force, info = validation.evaluate(params, coords)
    orient, g, diag = validation.evaluate(params, coords, original=True)
    if mode == "55A":
        extra, df = overlay.formula(coords, ids, coeff)
        ref[:, 2] += extra
        orient[:, 2] += extra
        force += df
        g += df
    net, torque = validation.bodies(params, coords, f - g)
    peak = validation.peak
    energy = peak(thermo[:, 1] - ref.sum(1))
    terms = peak(thermo[:, [7, 8, 3]] - ref)
    err = dict(
        energy=energy,
        terms=terms,
        force=peak(f - force),
        model_energy=peak(thermo[:, 1] - orient.sum(1)),
        net=peak(net),
        torque=peak(torque),
        system_force=peak(f.sum(1)),
        system_torque=peak(np.cross(coords, f).sum(1)),
    )
    n = len(params["molecules"]["left"]["z"])
    initial = np.asarray(params["initial"])
    i, j = np.triu_indices(initial.shape[0], 1)
    r = np.linalg.norm(coords[:, i] - coords[:, j], axis=-1)
    same = (i < n) == (j < n)
    err["rigid"] = peak((r - np.linalg.norm(initial[i] - initial[j], axis=1))[:, same])
    limit = 14 if params.get("profile") == "gas14" else 12
    values = [api.geometry(x.tolist(), ids, limit) for x in coords]
    bounds = {
        k: [min(v[k] for v in values), max(v[k] for v in values)]
        for k in ("distance_A", "angle_deg")
    }
    drift = peak(thermo[:, 6] - thermo[0, 6])
    if not drift <= 1e-3 or not all(val <= validation.LIMITS[k] for k, val in err.items()):
        raise ValueError(("Rigid trajectory failed", mode, drift, err))
    return dict(maximum=err, drift=drift, frames=len(f), contact=bounds, diagnostics=[info, diag])


def run_center(src, dst, binary, basis, truth, mode):
    root = dst / "input"
    output = api.execute(src, root, mode)
    if mode == "off" and any(digest(root / k) != digest(src / k) for k in api.FILES):
        raise ValueError("Disabled case changed the input")
    deck = read(root / "deck.json", output["deck"])
    params = read(root / "parameters.json", deck["parameters"])
    el, ids, n = api.sites(params)
    if tuple(basis["triplet"]) != ids or n != basis["n"]:
        raise ValueError("Model site changed")
    steps = deck["steps"]
    log, hashes = engine_case(binary, root, dst / "engine", deck["files"], steps + 1)
    x, f, t = frames(dst / "engine/frames.dump", log, len(params["initial"]), steps, True)
    np.testing.assert_allclose(x[0], params["initial"], rtol=0, atol=1e-10)
    checks = validate(params, x, f, t, ids, api.PARAMETERS[el], mode)
    ref = params["interaction"]["reference_pe"]
    energy = t[:, 1] - ref
    if not steps:
        with np.load(truth, allow_pickle=False) as z:
            np.testing.assert_allclose(x[0], z["x"][30], rtol=0, atol=1e-10)
            err = dict(
                energy=abs(float(energy[0] - z["energy"][30])),
                force=validation.peak(f[0] - z["f"][30]),
            )
        if not err["energy"] <= 1e-5 or not err["force"] <= 1e-4:
            raise ValueError(("Point mismatch", err))
        checks["center"] = err
    result = dict(
        checks=checks,
        source=digest(root / "inference.json"),
        initial=float(energy[0]),
        last=float(energy[-1]),
        outputs=hashes,
    )
    print(dst.parent.name, mode, steps, checks["drift"], checks["maximum"]["force"], flush=True)
    return result


def rerun(pair, archive, record, ref, dst, mode, binary):
    root = dst / "input"
    root.mkdir(parents=True)
    plan = read(pair / "scan/scan.json", record["p2"]["scan"])
    for name in ("inference.json", "deck.json", "parameters.json"):
        (dst / "first").mkdir(exist_ok=True)
        shutil.copyfile(pair / "first" / name, dst / "first" / name)
    params = read(pair / "first/parameters.json", record["p2"]["parameters"])
    el, ids, n = api.sites(params)
    if (
        tuple(record["triplet"]) != ids
        or ref["parameters"] != api.PARAMETERS[el]
        or n != record["n"]
    ):
        raise ValueError("Wrong coefficients or sites")
    expected = plan["files"] if mode == "off" else ref["inputs"]
    for name, h in plan["files"].items():
        path = pair / "scan" / name
        if digest(path) != h:
            raise ValueError(("Changed scan", name))
        if name == "system.in" and mode != "off":
            text = api.patch(path.read_text(), [v + 1 for v in ids], api.PARAMETERS[el])
            (root / name).write_text(text)
        else:
            shutil.copyfile(path, root / name)
        if digest(root / name) != expected[name]:
            raise ValueError(("Mismatch to original", name))
    text, hashes = engine_case(binary, root, dst / "engine", expected, 39)
    _, x, f, _, energy = native_rerun.reload(dst, plan, text)
    with np.load(archive, allow_pickle=False) as z:
        np.testing.assert_array_equal(x, z["x"])
        err = dict(energy=validation.peak(energy - z["energy"]), force=validation.peak(f - z["f"]))
    if not err["energy"] <= 1e-5 or not err["force"] <= 1e-4:
        raise ValueError("Different scan outputs")
    print(dst.parent.name, mode, err, flush=True)
    return dict(maximum=err, outputs=hashes, files=expected, frames=len(f))


def run(a):
    torch.set_num_threads(1)
    if digest(a.root / "evidence/spec.md") != inputs.PLAN or digest(a.binary) != ENGINE:
        raise ValueError("Invalid protocol or engine")
    score = read(a.study / "evaluation/report.json", inputs.RESULTS)
    model, matrix = freeze.readout(a.study, api.RELEASE)
    branch = model["choice"]["best"]
    for i, el in enumerate(native.ELEMENTS):
        if (
            branch != "element_4"
            or native.coefficients(el, (0.0, 0.0), branch, matrix[branch][i]) != api.PARAMETERS[el]
        ):
            raise ValueError("Deployment coefficients changed")
    native.validate_morse()
    previous = read(a.baseline / "index.json", CLEAN)
    active = read(a.candidate / "index.json", inputs.PROFILE)
    inp = read(a.fixtures / "index.json", FIXTURES)
    if (
        score["baseline"] != CLEAN
        or score["overlay"] != inputs.PROFILE
        or score["release"] != api.RELEASE
        or not score["verdict"]["joint_passed"]
        or len(score["ids"]) != 16
        or len(inp["records"]) != 32
    ):
        raise ValueError("Missing assessment")
    a.dest.mkdir()
    entries = {}
    for label in score["ids"]:
        pair = a.baseline / label / "p2"
        tag = label + "-" + branch
        control = previous["records"][label]
        new = active["records"][tag]
        for mode in MODES:
            trusted = (pair if mode == "off" else a.candidate / tag) / "observed.npz"
            if digest(trusted) != (control["p2"] if mode == "off" else new)["arrays"]:
                raise ValueError("Verification reference changed")
            key = label + "/" + mode
            if a.kind == "scan":
                row = rerun(pair, trusted, control, new, a.dest / key, mode, a.binary)
            else:
                source = label + "/" + a.kind
                folder = a.fixtures / source
                sig = inp["records"][source]
                if (
                    digest(folder / "request.json") != sig["request"]
                    or digest(folder / "base/inference.json") != sig["inference"]
                ):
                    raise ValueError("Wrong 57 fixture")
                row = run_center(folder / "base", a.dest / key, a.binary, control, trusted, mode)
            entries[key] = row
    print(
        save(
            a.dest / "index.json",
            dict(
                plan=inputs.PLAN,
                test=inputs.RESULTS,
                inputs=FIXTURES,
                engine=ENGINE,
                code=digest(Path(__file__)),
                wrapper=digest(Path(api.__file__)),
                kind=a.kind,
                records=entries,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "study", "baseline", "candidate", "fixtures", "binary", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("kind", choices=("scan", "point", "nve"))
    run(p.parse_args())
