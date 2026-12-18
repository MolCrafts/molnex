"""Check a standalone engineering directory, optionally rebuilding three single points.

Use -ISB for a dependency-free checksum check. The --build, --full and --lmp options
launch fresh isolated interpreters in a temporary directory, ignoring PYTHONPATH.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE = {
    "ethanol": (
        "3f2cd570769908de265971a36273b46993132d4be2af91c25bd6bb288236d8b8",
        10.870704514400007,
    ),
    "mixture": (
        "04d3bb1a6efa1d39a1899fc05e27fe3fee30b9c542d7b03a41679c2f68b431b8",
        -49.492411325648966,
    ),
    "point": (
        "f53c0f60078d834039c5c06b5048b05c6fbfb0a04e3c19df01d87450e83f43f5",
        -0.1588309511304189,
    ),
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(cwd, *cmd):
    env = dict(os.environ, MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    result = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=180,
    )
    if result.returncode:
        raise RuntimeError(result.stdout[-1800:])
    return result.stdout


def verify():
    """Match the files to the supplied list and weights to their compiled-in pins."""
    manifest = ROOT / "SHA256SUMS"
    expected = {manifest}
    for s in manifest.read_text().splitlines():
        stamp, name = s.split("  ", 1)
        path = ROOT / name
        if (
            path in expected
            or not path.is_file()
            or path.is_symlink()
            or not path.resolve().is_relative_to(ROOT)
            or checksum(path) != stamp
        ):
            raise ValueError(f"Unexpected or corrupt file {name}")
        expected.add(path)
    for name in ("src", "molpy-runtime", "general-ff-classical", "general-ff-compact-v2"):
        directory = ROOT / name
        if directory.is_symlink():
            raise ValueError(f"Unexpected link {directory}")
        for path in directory.rglob("*"):
            if path.is_symlink() or (not path.is_dir() and path not in expected):
                raise ValueError(f"Unexpected file {path}")
    assets = json.loads(run(ROOT, sys.executable, "-ISB", ROOT / "ff.py", "verify"))
    return dict(assets=assets, files=len(expected), sha256=checksum(manifest))


def cli_command(work, *args):
    return json.loads(run(work, sys.executable, "-IB", ROOT / "ff.py", *args))


def replay(work, exe):
    top = ROOT / "general-ff-classical/examples/topology.json"
    poses = top.with_name("poses.json")

    def cli(*args):
        return cli_command(work, *args)

    receipt = cli("build", "--smiles", "CCO", "--example", "--out", "ethanol")
    mix = cli("build", "--topology", top, "--profile", "opls-aa", "--out", "mixture")
    cli("render", "--table", "mixture", "--poses", poses, "--out", "mixture/native")
    point = cli("electrostatics", "--topology", top, "--out", "point")
    cli("electrostatic-render", "--table", "point", "--poses", poses, "--out", "point/native")
    hashes = dict(
        ethanol=receipt["table"], mixture=mix["table"], point=point["effective-0-off"]["table"]
    )
    results = {}
    for name, (expected, energy) in REFERENCE.items():
        if hashes[name] != expected:
            raise ValueError(
                f"Table differs from the reference CPU build for {name}: {hashes[name]}"
            )
        item = dict(table_sha256=hashes[name])
        if exe:
            lines = run(
                work / name / "native", exe, "-log", "none", "-in", "system.in"
            ).splitlines()
            values = [
                float(lines[i + 1].split()[1])
                for i, s in enumerate(lines)
                if s.split()[:2] == ["Step", "PotEng"]
            ]
            if len(values) != 1 or not math.isclose(energy, values[0], abs_tol=1e-9, rel_tol=0):
                raise ValueError(f"{name} expected {energy}, got {values}")
            item["energy_kcal_mol"] = values[0]
        results[name] = item
    return results


def full_check(work):
    """Exercise each CLI command in fresh processes with no training corpus."""
    sys.path.insert(0, str(ROOT))
    from ff import activate

    activate()
    import molpy as mp
    import numpy as np
    import torch

    from molzoo.general_ff import chemistry, render
    from molzoo.general_ff.electrostatics import MODES, tables
    from molzoo.general_ff.supervision import UNITS
    from molzoo.general_ff.validation import encode, read, require

    def cli(*args):
        return cli_command(work, *args)

    top = ROOT / "general-ff-classical/examples/topology.json"
    poses = top.with_name("poses.json")
    profiles = ("internal", "gaff2", "opls-aa")
    both = ("spice", "joint")
    options = [a for name in both for a in ("--readout", name)]
    options += [a for name in profiles for a in ("--profile", name)]
    builds = cli("build", "--topology", top, *options, "--poses", poses, "--out", "six")
    require(set(builds) == {f"{r}-{p}" for r in both for p in profiles}, "Missing targets")
    for key, info in builds.items():
        path = work / "six" / key
        require(checksum(path / "table.json") == info["table"], "Changed classical table")
        require((path / "native/system.in").is_file(), "Missing classical deck")
        render.PreparedTable(render.read_table(path))
    require(builds["spice-opls-aa"]["table"] == REFERENCE["mixture"][0], "Shared target drift")
    contact = cli("contacts", "--table", "six/spice-internal", "--poses", poses, "--forces")
    net = np.asarray(contact["forces_kcal_per_A"]).sum(0)
    require(np.max(abs(net)) < 1e-9 and contact["atom_pairs"] > 0, "Contact force imbalance")
    modes = [a for mode in MODES for a in ("--mode", mode.key)]
    plan = cli("plan", "--topology", top, *modes)
    books = cli("electrostatics", "--topology", top, *modes, "--out", "books")
    require(set(plan["outputs"]) == set(books) and len(books) == 12, "Unexpected mode list")
    require(books[MODES[0].key]["table"] == REFERENCE["point"][0], "Shared charge table drift")
    decks = 0
    for mode in MODES:
        path = work / "books" / mode.key
        require(checksum(path / "parameters.json") == books[mode.key]["table"], "Table drift")
        book = tables.read_table(path)
        for active in (False, True) if mode.responsive else (False,):
            files = tables.render(book, read(poses), on=active)
            require("system.in" in files, "Missing electrostatic deck")
            decks += 1

    # Only restart consistency is measured. These synthetic labels have no physical meaning.
    text, mol = chemistry.prepare("CCO")
    x = chemistry.coordinates(mol, seed=140)
    heavy = chemistry.read_graph("CCO")
    heavy.coords = x[:3]
    frame = heavy.to_frame()
    frame.meta["sdf_dimension"] = "3D"
    mp.io.write_sdf(work / "alcohol.sdf", frame)
    sdf = cli("build", "--sdf", "alcohol.sdf", "--out", "sdf")
    row = render.read_table(work / "sdf")["templates"]["molecule"]
    require(sdf["native"] and row["z"] == chemistry.numbers(mol), "SDF hydrogen mismatch")
    xyz = np.stack([x * scale for scale in np.linspace(0.99, 1.01, 7)])
    labels = dict(
        atomic_numbers=mol.atomic_numbers().tolist(),
        positions=xyz.tolist(),
        energies=np.linspace(-1, 1, len(xyz)).tolist(),
        forces=np.zeros_like(xyz).tolist(),
    )
    (work / "top.json").write_bytes(encode(dict(templates=dict(alcohol=text))))
    (work / "labels.json").write_bytes(encode(dict(units=UNITS, templates=dict(alcohol=labels))))
    fit = ("fit", "--topology", "top.json", "--labels", "labels.json")
    first = cli(*fit, "--steps", "2", "--out", "first.pt")
    resumed = cli(*fit, "--steps", "3", "--resume", "first.pt", "--out", "resumed.pt")
    full = cli(*fit, "--steps", "5", "--out", "full.pt")
    left, right = (
        torch.load(work / f"{name}.pt", map_location="cpu", weights_only=True)
        for name in ("resumed", "full")
    )
    for key in ("model", "optimizer"):
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
    require(first["first_batch"] == full["first_batch"], "Changed initial objective")
    require(resumed["last_batch"] == full["last_batch"], "Changed resumed objective")
    candidate = cli("build", "--smiles", "CCO", "--candidate", "resumed.pt", "--out", "trial")
    require(
        candidate["experimental"] and candidate["model_sha256"] == full["model_sha256"],
        "Unexpected candidate",
    )
    require(
        cli("build", "--smiles", "CCO", "--out", "after")["table"] == REFERENCE["ethanol"][0],
        "Frozen weights changed",
    )
    return dict(
        classical_tables=len(builds),
        electrostatic_tables=len(books),
        electrostatic_inputs=decks,
        contact_pairs=contact["atom_pairs"],
        sdf_atoms=len(row["z"]),
        synthetic_steps=full["last_batch"]["step"],
        resume_exact=True,
        experimental_candidate=True,
        frozen_unchanged=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", action="store_true", help="Rebuild the reference CPU tables")
    p.add_argument("--full", action="store_true", help="Also check SDF, all modes and training")
    p.add_argument("--lmp", help="Also run LAMMPS on all three inputs")
    args = p.parse_args()
    result = verify()
    if args.build or args.full or args.lmp:
        exe = shutil.which(args.lmp) if args.lmp else None
        if args.lmp and not exe:
            raise FileNotFoundError(args.lmp)
        with tempfile.TemporaryDirectory(prefix="mnx-check-") as folder:
            result["cases"] = replay(Path(folder), Path(exe).resolve() if exe else None)
            if args.full:
                result["integration"] = full_check(Path(folder))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
