"""Run a signed water input via MolPy's LammpsEngine. The engine alone advances time."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import molpy as mp

from nonbonded.identity import digest, read, save
from polar_liquid import cells

PRESSURE = "0199a63cebb390edd48e9d4335bb062e56ef63a3d8aba2362c2993d411daa5c8"


def validate(root, stage, stamp, lmp):
    if not stamp or digest(lmp) != cells.BINARY:
        raise ValueError("Missing evidence or different engine")
    folder = root / "inputs" / stage
    h = read(folder / "index.json", stamp)
    if (
        h["stage"] != stage
        or h["verified"] != cells.PROOF
        or h["spec"] != cells.SPEC
        or digest(root / "evidence/spec.md") != cells.SPEC
        or h["code"] != digest(Path(cells.__file__))
        or h["exporter"] != digest(Path(cells.export.__file__))
        or h["helper"] != digest(Path(cells.liquid.__file__))
        or h["geometry"] != digest(root / "records/geometry.npz")
        or h["prefix"] != digest(root / "records/through-65536.dump")
    ):
        raise ValueError("Invalid liquid input")
    if stage == "pressure" and stamp != PRESSURE:
        raise ValueError("Pressure design changed")
    return folder, h


def trial(args, folder, h, key, mesh):
    case = h["cases"][key]
    paths = {k: folder / key / k for k in case["files"]}
    paths["system.key"] = folder / f"mesh-{mesh}.key"
    expected = dict(case["files"]) | {"system.key": h["grids"][str(mesh)]}
    if set(paths) != set(cells.export.FILES) or any(
        digest(v) != expected[k] for k, v in paths.items()
    ):
        raise ValueError("Mismatched native inputs")
    target = args.root / "trial" / args.stage / f"{key}-{mesh}"
    target.mkdir(parents=True)
    for k, f in paths.items():
        if k != "system.in":
            (target / k).write_bytes(f.read_bytes())
    cfg = mp.config.load_config(
        {
            "engine": {
                "lammps": {
                    "executable": str(args.lmp.resolve()),
                    "launcher": [],
                    "timeout": args.limit,
                    "env_vars": {"OMP_NUM_THREADS": "1"},
                }
            }
        }
    )
    driver = mp.engine.LammpsEngine(config=cfg)
    print("start", args.stage, key, mesh, time.time(), flush=True)
    start = time.monotonic()
    driver.run(paths["system.in"], workdir=target, capture_output=True)
    elapsed = time.monotonic() - start
    if any(digest(target / k) != v for k, v in expected.items()):
        raise ValueError("Changed engine file")
    log = target / "log.lammps"
    text = log.read_text()
    if (
        not text.startswith("LAMMPS (22 Jul 2025 - Update 4)")
        or "ERROR:" in text
        or "WARNING:" in text
        or "Loop time of " not in text
        or "AMOEBA group count: 729" not in text
    ):
        raise ValueError((target, text[-510:]))
    files = {f.name: digest(f) for f in target.iterdir() if f.is_file() and f.name not in expected}
    info = dict(
        spec=cells.SPEC,
        index=args.stamp,
        case=key,
        mesh=mesh,
        inputs=expected,
        outputs=files,
        molpy=mp.__version__,
        seconds=elapsed,
        engine=cells.BINARY,
        driver=digest(Path(__file__)),
    )
    stamp = save(target / "status.json", info)
    print("done", key, mesh, round(elapsed, 3), stamp, flush=True)
    return stamp


def main(args):
    folder, h = validate(args.root, args.stage, args.stamp, args.lmp)
    meshes = args.meshes or sorted(map(int, h["grids"]), reverse=True)
    cases = args.cases or sorted(h["cases"])
    if not set(meshes) <= set(map(int, h["grids"])) or not set(cases) <= set(h["cases"]):
        raise ValueError("Unknown requested inputs")
    for mesh in meshes:
        for key in cases:
            trial(args, folder, h, key, mesh)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lmp", type=Path)
    p.add_argument("stage")
    p.add_argument("stamp")
    p.add_argument("--limit", type=int, default=180)
    p.add_argument("--meshes", nargs="+", type=int)
    p.add_argument("--cases", nargs="+")
    main(p.parse_args())
