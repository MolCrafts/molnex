"""Replay static response decks in a clean process and check every force component."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
from verify_field import evaluate

from native_switches import deck, digest, frames, read, run_engine, write

SHAPES = ("base", "rotated", "reverse", "separated", "perturbed")
R = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
PAIRS = {
    "methane-oxirane": ("qm7b-0001", "qm7b-0706"),
    "alkyne-aziridine": ("qm7b-0014", "qm7b-0298"),
    "ethane-ring": ("qm7b-0082", "qm7b-0137"),
    "aldehyde-nitrile": ("qm7b-1596", "qm7b-0393"),
    "three-components": ("qm7b-0194", "qm7b-0393", "qm7b-0194"),
    "halogen-sulfur": ("chloromethane", "sulfide"),
    "water-ammonia": ("water", "ammonia"),
    "water2": ("water", "water"),
}


def starting(root):
    graphs = read(root / "analysis/graphs.json")["records"]
    xyz = {r["uid"]: r["x"] for r in read(root / "analysis/tensors.json")}
    selected = {k for v in PAIRS.values() for k in v if k.startswith("qm7b")}
    coord = {r["uid"]: (r["smiles"], xyz[r["uid"]]) for r in graphs if r["uid"] in selected}
    coord.update(
        {
            "water": ("[O:1]([H:2])[H:3]", [[0, 0, 0], [0.9572, 0, 0], [-0.24, 0.927, 0]]),
            "ammonia": (
                "[N:1]([H:2])([H:3])[H:4]",
                [[0, 0, 0.38], [0.94, 0, 0], [-0.47, 0.814, 0], [-0.47, -0.814, 0]],
            ),
            "chloromethane": (
                "[C:1]([H:2])([H:3])([H:4])[Cl:5]",
                [
                    [0, 0, 0],
                    [0.63, -0.63, -0.63],
                    [-0.63, 0.63, -0.63],
                    [-0.63, -0.63, 0.63],
                    [1.026, 1.026, 1.026],
                ],
            ),
            "sulfide": ("[S:1]([H:2])[H:3]", [[0, 0, 0], [1.34, 0, 0], [-0.05, 1.339, 0]]),
        }
    )
    return coord


def layout(coord, pair, shape):
    rng = np.random.default_rng(138)
    moves = np.array([[0.0, 0.0, 0.0], [4.4, 0.35, -0.23], [1.9, 4.5, 0.71]])
    if shape == "separated":
        moves *= 1.34
    entries = []
    for j, name in enumerate(pair):
        smiles, original = coord[name]
        x = np.array(original, dtype=float)
        x = x - x.mean(0)
        for _ in range(j):
            x = x @ R
        x += moves[j]
        if shape == "perturbed":
            x += rng.normal(size=x.shape) * 0.025
        if shape == "rotated":
            x = x @ R + [0.48, 1.07, -0.71]
        entries.append(dict(species=name, smiles=smiles, xyz_A=x.tolist()))
    if shape == "reverse":
        entries.reverse()
    return entries


def prepare(root, checkpoint, output):
    from response_native import PROFILE, export

    coord = starting(root)
    selected = read(root / "analysis/response_report.json")["selection"]
    if selected != "context":
        raise ValueError("Wrong selected arm")
    alpha = root / "runs" / selected / "model.pt"
    expected = read(root / "analysis/response_tables.json")[selected]
    cases = []
    signatures = {}
    for group, pair in PAIRS.items():
        for shape in SHAPES:
            for on in (False, True):
                label = f"{group}/r0-p{int(on)}/{shape}"
                folder = output / label
                req = dict(
                    profile=PROFILE,
                    components=layout(coord, pair, shape),
                    electrostatics=dict(permanent_rank=0, polarization=on, penetration=False),
                )
                export(req, checkpoint, folder, alpha if on else root / "absent.pt")
                tables = read(folder / "sites.json")
                if set(tables) != set(pair):
                    raise ValueError("Wrong species")
                for k, t in tables.items():
                    if k in expected and on:
                        np.testing.assert_allclose(
                            t["alpha_A3"], expected[k]["alpha"], rtol=0, atol=1e-11
                        )
                    for col in ("q_e", "alpha_A3") if on else ("q_e",):
                        if signatures.setdefault((k, col), t[col]) != t[col]:
                            raise ValueError("Position-dependent or inconsistent parameter")
                cases.append(dict(label=label, hash=digest(folder / "manifest.json")))
        print("static", group, len(cases), flush=True)
    write(
        output / "catalogue.json",
        dict(
            cases=cases,
            profiles=len(PAIRS),
            geometries=list(SHAPES),
            parent=digest(checkpoint),
            response=digest(alpha),
        ),
    )


def check_case(root, case, engine, libs):
    location = root / case["label"]
    spec, files = deck(location, case["hash"])
    if spec["rank"] != 0 or spec["polarization"] != (len(files) == 4):
        raise ValueError("Unexpected pair style")
    req = read(location / "request.json")
    tables = read(location / "sites.json")
    xyz = np.concatenate([m["xyz_A"] for m in req["components"]])
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        log = run_engine(location, path, files, engine, libs)
        series, samples = frames(path, log, len(xyz), spec["polarization"])
    np.testing.assert_allclose(samples[0, :, :3], xyz, rtol=0, atol=1e-13)
    errors = dict(
        permanent=0.0, polar=0.0, total=0.0, force=0.0, finite_difference=0.0, residual=0.0
    )
    minima = []
    for index, (row, frame) in enumerate(zip(series, samples, strict=True)):
        physics = evaluate(
            frame[:, :3], req, tables, difference=index == 0 and case["label"].endswith("base")
        )
        for name, j in (("permanent", 7), ("polar", 8), ("total", 1)):
            errors[name] = max(errors[name], abs(float(row[j]) - physics[name]))
        errors["force"] = max(errors["force"], float(np.abs(frame[:, 3:] - physics["force"]).max()))
        for name in ("finite_difference", "residual"):
            errors[name] = max(errors[name], physics.get(name, 0.0))
        if spec["polarization"]:
            minima.append(physics["minimum_eigenvalue"])
        elif row[8] != 0:
            raise ValueError("Induction leaked into q only")
    if (
        max(errors[k] for k in ("total", "permanent", "polar")) > 1e-6
        or errors["force"] > 1e-5
        or errors["residual"] > 1e-10
        or errors["finite_difference"] > 1e-5
    ):
        raise ValueError((case, errors))
    return dict(
        on=spec["polarization"],
        files=files,
        atoms=len(xyz),
        molecules=spec["molecules"],
        minimum_eigenvalue=min(minima) if minima else None,
        errors=errors,
        thermo=series.tolist(),
        frames=samples.tolist(),
    )


def replay(src, engine, libs, dest):
    meta = read(src / "catalogue.json")
    cases = meta["cases"]
    expected = {f"{group}/r0-p{on}/{shape}" for group in PAIRS for on in (0, 1) for shape in SHAPES}
    if len(cases) != len(expected) or {r["label"] for r in cases} != expected:
        raise ValueError("Incomplete native tests")
    results = {}
    for case in cases:
        label = case["label"]
        results[label] = check_case(src, case, engine, libs)
        if label.endswith("/base"):
            print(
                label,
                results[label]["thermo"][0][-2:],
                results[label]["errors"]["force"],
                flush=True,
            )
    for group in PAIRS:
        for on in (0, 1):
            prefix = f"{group}/r0-p{on}/"
            base = results[prefix + "base"]
            for shape in ("rotated", "reverse"):
                np.testing.assert_allclose(
                    np.array(base["thermo"])[:, [1, 7, 8]],
                    np.array(results[prefix + shape]["thermo"])[:, [1, 7, 8]],
                    rtol=0,
                    atol=1e-7,
                )
            f = np.array(base["frames"])[:, :, 3:]
            rotated = np.array(results[prefix + "rotated"]["frames"])[:, :, 3:]
            np.testing.assert_allclose(f @ R, rotated, rtol=0, atol=1e-6)
            if on and abs(base["thermo"][0][8]) < 1e-10:
                raise ValueError("Unobserved induction")
    top = {
        k: max(r["errors"][k] for r in results.values())
        for k in next(iter(results.values()))["errors"]
    }
    record = dict(
        engine=digest(engine),
        catalogue=digest(src / "catalogue.json"),
        inputs=len(results),
        frames=sum(len(r["thermo"]) for r in results.values()),
        maxima=top,
        cases=results,
    )
    write(dest, record)
    print("verified", len(results), top)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    make = sub.add_parser("export")
    for k in ("root", "checkpoint", "output"):
        make.add_argument(k, type=Path)
    run = sub.add_parser("replay")
    for k in ("source", "engine", "record"):
        run.add_argument(k, type=Path)
    run.add_argument("--library-path", default="")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.action == "export":
        prepare(args.root, args.checkpoint, args.output)
    else:
        replay(args.source, args.engine, args.library_path, args.record)
