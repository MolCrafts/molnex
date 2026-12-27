"""Exercise native LAMMPS branches without callbacks or an in-engine model."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from verify_moments import evaluate

from native_tables import frames as codec

BASE = np.array(
    [
        [0, 0, 0],
        [0.956, 0, 0],
        [-0.238, 0.927, 0],
        [3, 0.26, 0.24],
        [3.37, 0.69, 1.049],
        [3.716, -0.302, -0.06],
    ],
    float,
)
SULFIDE = np.array([[0.74, 3.15, 0.7], [1.75, 3.9, 0.24], [1.28, 3.08, 1.927]])
THIRD = np.array([[0.74, 3.15, 0.7], [1.45, 3.68, 0.38], [0.12, 3.8, 1.004]])
TURN = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
GEOMETRIES = ("base", "rotated", "exchanged", "separated", "distorted")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def structures():
    for family, third in (("water2", None), ("mixed", SULFIDE), ("water3", THIRD)):
        x = BASE.copy() if third is None else np.vstack([BASE, third])
        variants = {
            "base": x,
            "rotated": x @ TURN + [0.4, -0.8, 0.2],
            "exchanged": x.reshape(-1, 3, 3)[:, [0, 2, 1]].reshape(-1, 3),
            "separated": x.copy(),
            "distorted": x.copy(),
        }
        variants["separated"][3:6] += [2.0, 0.7, -0.2]
        variants["distorted"][1] += [-0.02, 0.04, 0.08]
        variants["distorted"][3:6] += np.array(
            [[-0.31, 0.16, 0.04], [-0.35, 0.12, 0.07], [-0.32, 0.19, 0.03]]
        )
        for state, coords in variants.items():
            components = [
                dict(
                    species="H2S" if family == "mixed" and i == 2 else "H2O", xyz_A=pts.tolist()
                )
                for i, pts in enumerate(coords.reshape(-1, 3, 3))
            ]
            yield family, state, components


def model_check(checkpoint):
    from native_moments import SPECIES, molecule, moment_rows
    from verify_moments import vectors

    from axes import basis, moments
    from predict import axes_for, load_model

    model, _ = load_model(checkpoint)
    maximum = 0.0
    with torch.inference_mode():
        for species in SPECIES:
            g = molecule(species)
            full = model(g)
            recipe = axes_for(g)
            for rank in (0, 1, 2):
                reduced = moment_rows(model, species, rank)
                q = torch.tensor(reduced["q_e"], dtype=torch.float64)
                coeff = torch.tensor(reduced["coefficients"], dtype=torch.float64)
                torch.testing.assert_close(q, full["charge"], atol=1e-12, rtol=0)
                for x in (BASE[:3], THIRD, SULFIDE, SULFIDE @ TURN):
                    pos = torch.from_numpy(x)
                    mu, tensor = moments(full["coefficients"], *basis(pos, recipe))
                    if rank < 1:
                        mu = torch.zeros_like(mu)
                    if rank < 2:
                        tensor = torch.zeros_like(tensor)
                    m, t = vectors(pos, coeff)
                    maximum = max(
                        maximum,
                        float((mu - m).abs().max()),
                        float((tensor - 3 * t).abs().max()),
                    )
    if maximum > 1e-11:
        raise ValueError("Selected readout differs from complete head")
    return maximum


def prepare(root, checkpoint):
    from native_moments import PROFILE, RESPONSE, export

    root.mkdir(parents=True, exist_ok=False)
    qa = model_check(checkpoint)
    rows = []
    for family, state, components in structures():
        for polar in [False] if family == "mixed" else [False, True]:
            for rank in range(3):
                props = dict(permanent_rank=rank, penetration=False, polarization=polar)
                request = dict(
                    profile=PROFILE,
                    electrostatics=props,
                    components=components,
                    response=RESPONSE if polar else None,
                )
                label = f"{family}/r{rank}-p{int(polar)}/{state}"
                report = export(request, checkpoint, root / label)
                if report["inferences"] != 1 + (family == "mixed"):
                    raise ValueError("Unexpected template count")
                rows.append(dict(label=label, hash=digest(root / label / "manifest.json")))
    if len(rows) != 75:
        raise ValueError("Incomplete switch matrix")
    write(root / "catalogue.json", dict(weights=digest(checkpoint), head_error=qa, cases=rows))
    print("prepared", len(rows), qa, flush=True)


def deck(path, stamp):
    if digest(path / "manifest.json") != stamp:
        raise ValueError("Changed manifest")
    spec = read(path / "manifest.json")
    for k, v in spec["files"].items():
        if Path(k).name != k or digest(path / k) != v:
            raise ValueError("Incorrect static file")
    files = ["system.data", "system.in"]
    if spec["rank"] or spec["polarization"]:
        files += ["system.prm", "system.key"]
    if sorted(files) != sorted(spec["engine_files"]):
        raise ValueError("Unexpected engine dependency")
    return spec, files


def run_engine(src, work, files, engine, libs):
    for name in files:
        shutil.copyfile(src / name, work / name)
    env = dict(PATH="/usr/bin:/bin", HOME=str(work), OMP_NUM_THREADS="1")
    if libs:
        env["LD_LIBRARY_PATH"] = libs
    p = subprocess.run(
        [engine, "-in", "system.in", "-screen", "none"],
        env=env,
        cwd=work,
        text=True,
        capture_output=True,
        timeout=120,
    )
    log = work / "log.lammps"
    text = log.read_text() if log.exists() else ""
    if p.returncode or "ERROR:" in text or "WARNING:" in text:
        raise ValueError((src, (text + p.stderr)[-1100:]))
    if not text.startswith("LAMMPS (22 Jul 2025 - Update 4)"):
        raise ValueError("Unvalidated engine version")
    return text


def frames(work, log, n, advanced):
    samples = []
    with mp.io.lammps.LammpsDumpReader(work / "frames.dump") as reader:
        for i, frame in zip(range(6), reader, strict=True):
            row = codec.dump_rows(frame, ("id",) + codec.POSITION + codec.FORCE, n, step=i)
            samples.append(row[:, 1:])
    lines = log.splitlines()
    header = "Step PotEng E_coul E_vdwl E_mol KinEng TotEng".split()
    if advanced:
        header += ["c_parts[4]", "c_parts[5]"]
    (index,) = [j for j, row in enumerate(lines) if row.split() == header]
    series = np.loadtxt(lines[index + 1 : index + 7])
    np.testing.assert_array_equal(series[:, 0], np.arange(6))
    np.testing.assert_allclose(series[:, 1], series[:, 2], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(series[:, 3:5], np.zeros((6, 2)))
    np.testing.assert_allclose(series[:, 1] + series[:, 5], series[:, 6], rtol=0, atol=1e-11)
    series = series if advanced else np.column_stack([series, series[:, 2], np.zeros(6)])
    if not np.isfinite(series).all() or not np.isfinite(samples).all():
        raise ValueError("Nonfinite native evaluation")
    return series, np.asarray(samples)


def one(folder, case, engine, libs):
    path = folder / case["label"]
    meta, files = deck(path, case["hash"])
    req = read(path / "request.json")
    tables = read(path / "permanent.json")
    xyz = np.concatenate([r["xyz_A"] for r in req["components"]])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        log = run_engine(path, work, files, engine, libs)
        series, data = frames(work, log, len(xyz), len(files) == 4)
    np.testing.assert_allclose(data[0, :, :3], xyz, rtol=0, atol=1e-13)
    errors = dict(
        total=0.0, permanent=0.0, polar=0.0, force=0.0, residual=0.0, finite_difference=0.0
    )
    response = []
    for i, (row, frame) in enumerate(zip(series, data, strict=True)):
        ref = evaluate(
            frame[:, :3], req, tables, difference=i == 0 and case["label"].endswith("/base")
        )
        for k, index in (("total", 1), ("permanent", 7), ("polar", 8)):
            errors[k] = max(errors[k], abs(float(row[index]) - ref[k]))
        errors["force"] = max(errors["force"], float(abs(frame[:, 3:] - ref["force"]).max()))
        for k in ("residual", "finite_difference"):
            errors[k] = max(errors[k], ref.get(k, 0.0))
        if meta["polarization"]:
            response.append([ref["minimum_eigenvalue"], ref["peak_induced"]])
        elif row[8] != 0:
            raise ValueError("Induction was not disabled")
    if (
        max(errors[k] for k in ("total", "permanent", "polar")) > 1e-6
        or errors["force"] > 1e-5
        or errors["residual"] > 1e-10
    ):
        raise ValueError((path, errors))
    return dict(
        errors=errors,
        rank=meta["rank"],
        polarization=meta["polarization"],
        coefficients=meta["files"]["permanent.json"],
        engine_files=files,
        response=response,
        thermo=series.tolist(),
        observed=data.tolist(),
        max_drift=float(abs(series[:, 6] - series[0, 6]).max()),
    )


def consistency(results):
    highest = 0.0
    for key, data in results.items():
        family, mode, name = key.split("/")
        base = results[f"{family}/{mode}/base"]
        if data["coefficients"] != base["coefficients"]:
            raise ValueError("Static table depends on coordinates")
        if name not in ("rotated", "exchanged"):
            continue
        target = np.array(base["observed"])
        if name == "rotated":
            target[:, :, :3] = target[:, :, :3] @ TURN + [0.4, -0.8, 0.2]
            target[:, :, 3:] = target[:, :, 3:] @ TURN
        else:
            target = target.reshape(6, -1, 3, 6)[:, :, [0, 2, 1], :].reshape(target.shape)
        np.testing.assert_allclose(data["observed"], target, atol=1e-7, rtol=0)
        np.testing.assert_allclose(data["thermo"], base["thermo"], atol=1e-8, rtol=0)
        highest = max(highest, float(abs(np.asarray(data["observed"]) - target).max()))
    return highest


def replay(root, engine, record, libs):
    guide = read(root / "catalogue.json")
    results = {}
    for case in guide["cases"]:
        label = case["label"]
        out = one(root, case, engine, libs)
        results[label] = out
        if label.endswith("/base"):
            print(label, out["thermo"][0][7:], out["errors"]["force"], flush=True)
    if len(results) != 75 or len(guide["cases"]) != 75:
        raise ValueError("Wrong number of cases")
    equiv = consistency(results)
    errors = {
        k: max(row["errors"][k] for row in results.values())
        for k in next(iter(results.values()))["errors"]
    }
    report = dict(
        cases=len(results),
        frames=6 * len(results),
        weights=guide["weights"],
        engine=digest(engine),
        catalogue=digest(root / "catalogue.json"),
        checks=errors,
        head_error=guide["head_error"],
        max_symmetry_error=equiv,
        results=results,
    )
    write(record, report)
    print("accepted", errors, equiv, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    p = cli.add_subparsers(dest="action", required=True)
    exporter = p.add_parser("prepare")
    exporter.add_argument("folder", type=Path)
    exporter.add_argument("checkpoint", type=Path)
    replay_cli = p.add_parser("replay")
    for arg in ("folder", "engine", "record"):
        replay_cli.add_argument(arg, type=Path)
    replay_cli.add_argument("--library-path")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action == "prepare":
        prepare(args.folder, args.checkpoint)
    else:
        replay(args.folder, args.engine.resolve(), args.record, args.library_path)
