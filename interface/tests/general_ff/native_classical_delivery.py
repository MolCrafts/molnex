"""Exercise the installed CLI in isolation and compare native singles with a table-only rerun."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from field_response.common import digest, read, require, save
from native_bonded_profiles import ENGINE

LAUNCH = """
import importlib.util, json, runpy, sys
paths, minimal = json.loads(sys.argv.pop(1))
sys.path[:0] = paths
del sys.argv[0]
for module in (["rdkit", "torch", "scipy", "h5py"] if minimal else ["rdkit"]):
    if importlib.util.find_spec(module) is not None:
        raise RuntimeError("Unexpected isolated dependency " + module)
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def dependencies(parser):
    parser.add_argument(
        "--molpy-site",
        type=Path,
        action="append",
        default=[],
        help="Explicit MolPy runtime directories for replay and compilation",
    )
    parser.add_argument(
        "--build-site",
        type=Path,
        action="append",
        default=[],
        help="Additional compilation-only dependencies",
    )


def launch(a, entry):
    """Use the standard library for verification and explicit sites for chemistry."""
    runtime = a.molpy_site or [a.site]

    def call(paths, minimal):
        sites = list(dict.fromkeys(str(p.resolve(strict=True)) for p in paths))
        return [sys.executable, "-ISB", "-c", LAUNCH, json.dumps([sites, minimal]), entry]

    verify = [sys.executable, "-ISB", entry, "verify"]
    replay = call(runtime, bool(a.molpy_site))
    build = call([*runtime, a.site, *a.build_site], False) + ["build"]
    return verify, replay, build


def command(args, folder, *, reject=False):
    run = subprocess.run(
        list(map(str, args)), cwd=folder, capture_output=True, check=False, text=True, timeout=180
    )
    if reject:
        require(run.returncode != 0 and "Input rejected" in run.stderr, run.stderr[-800:])
    else:
        require(run.returncode == 0, (run.stdout[-300:], run.stderr[-900:]))
    return run.stdout


def energy(lmp, folder):
    out = command([lmp, "-log", "none", "-in", "system.in"], folder)
    require("ERROR" not in out and "WARNING" not in out, "Invalid native run")
    rows = [r.split() for r in out.splitlines() if len(r.split()) == 11 and r.split()[0] == "0"]
    require(len(rows) == 1 and np.isfinite(np.asarray(rows[0], float)).all(), "No single point")
    return float(rows[0][1])


def molecule(work):
    m = mp.perceive.add_hydrogens(chemistry.read_graph("CCO"))
    poses = [chemistry.coordinates(m, seed).tolist() for seed in range(148, 152)]
    require(len({str(x) for x in poses}) == 4, "Repeated conformer samples")
    path = work / "example.sdf"
    m.coords = np.asarray(poses[0])
    chemistry.write_sdf(path, m, "example")
    calib = work / "calibration.json"
    save(calib, dict(molecule=poses[:3]))
    held = work / "test.json"
    atom = [
        [i + 1, a["atomic_number"], *v]
        for i, (a, v) in enumerate(zip(m.atoms, poses[-1], strict=True))
    ]
    save(held, dict(instances=[dict(template="molecule", atoms=atom[::-1])]))
    return path, calib, held


def measure(a, folder):
    root = a.kit.resolve()
    entry = root / "classical_ff.py"
    verify, isolated, compiler = launch(a, entry)
    manifest = command(verify, folder)
    poses = root / "examples/poses.json"
    topo = root / "examples/topology.json"
    results = {}
    for mode in ("spice", "joint"):
        for profile in ("internal", "gaff2", "opls-aa"):
            name = f"{mode}-{profile}"
            dest = folder / name
            info = json.loads(
                command(
                    [
                        *compiler,
                        "--readout",
                        mode,
                        "--profile",
                        profile,
                        "--topology",
                        topo,
                        "--poses",
                        poses,
                        "--out",
                        dest,
                    ],
                    folder,
                )
            )
            require(
                info["native"] and digest(dest / "table.json") == info["table"], "Incorrect table"
            )
            cmd = [*isolated, "render", "--table", dest, "--poses", poses, "--out", dest / "replay"]
            command(cmd, folder)
            for key in ("system.in", "system.data"):
                require(
                    digest(dest / "native" / key) == digest(dest / "replay" / key),
                    "Nonidentical replay",
                )
            e = energy(a.lmp, dest / "replay")
            results[name] = dict(energy=e, table=info["table"])
            print(name, e, flush=True)
    require(
        all(
            results["spice-" + p]["energy"] != results["joint-" + p]["energy"]
            for p in ("internal", "gaff2", "opls-aa")
        ),
        "Joint branch not exercised",
    )
    one = folder / "joint-internal"
    fragments = read(poses)["instances"]
    energies = []
    for i, fragment in enumerate(fragments):
        source = folder / f"pose-{i}.json"
        save(source, dict(instances=[fragment]))
        command(
            [*isolated, "render", "--table", one, "--poses", source, "--out", folder / str(i)],
            folder,
        )
        energies.append(energy(a.lmp, folder / str(i)))
    cmd = [*isolated, "contacts", "--table", one, "--poses", poses, "--forces"]
    contacts = json.loads(command(cmd, folder))
    diff = abs(contacts["interaction_kcal"] - (results["joint-internal"]["energy"] - sum(energies)))
    require(diff < 1.0e-8, "Pair energy by subtraction")
    instance = next(x for x in fragments if x["template"] == "alcohol")
    cluster = folder / "short.json"
    pair = [instance, json.loads(json.dumps(instance))]
    # Ensure the short-range option changes a real table, away from singularities.
    for atom in pair[1]["atoms"]:
        atom[2] += 0.31
        atom[3] += 0.15
        atom[4] += 2.28
    save(cluster, dict(instances=pair))
    cmd = [*isolated, "contacts", "--table", one, "--poses", cluster, "--forces"]
    old, new = [json.loads(command([*cmd, "--core", k], folder)) for k in ("lj", "inner")]
    require(
        new["modified_pairs"] > 0
        and new["vdw_kcal"] < old["vdw_kcal"]
        and new["coulomb_kcal"] == old["coulomb_kcal"],
        "Invalid pair correction",
    )
    force = np.array(new["forces_kcal_per_A"])
    require(np.max(abs(force.sum(0))) / (1 + np.max(abs(force))) < 1.0e-10, "Momentum")
    print("contacts", diff, new["modified_pairs"], flush=True)
    sdf, calib, unseen = molecule(folder)
    target = folder / "calibrated"
    command(
        [
            *compiler,
            "--readout",
            "joint",
            "--sdf",
            sdf,
            "--profile",
            "opls-aa",
            "--calibration",
            calib,
            "--out",
            target,
        ],
        folder,
    )
    entry = read(target / "table.json")["templates"]["molecule"]
    require(
        entry["projection"]["calibration_frames"] == 3
        and entry["z"] == [6, 6, 8, 1, 1, 1, 1, 1, 1],
        "SDF map",
    )
    command(
        [*isolated, "render", "--table", target, "--poses", unseen, "--out", target / "held"],
        folder,
    )
    results["sdf"] = dict(
        in_sample=energy(a.lmp, target / "native"), extra=energy(a.lmp, target / "held")
    )
    negative = folder / "rejected"
    for arg in (
        ["--smiles", "[NH4+]"],
        ["--smiles", "CC.O"],
        ["--sdf", sdf, "--calibration", calib],
    ):
        command([*compiler, *arg, "--out", negative], folder, reject=True)
        require(not negative.exists(), "Partial failed export")
    (target / "table.json").write_text("{}")
    command(
        [*isolated, "render", "--table", target, "--poses", unseen, "--out", negative],
        folder,
        reject=True,
    )
    return dict(
        manifest=manifest.strip(),
        readouts=results,
        pair_energy_error=diff,
        negative=4,
        inner_count=new["modified_pairs"],
        subtraction_cases=len(energies),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "site", "lmp", "out"):
        parser.add_argument(name, type=Path)
    dependencies(parser)
    a = parser.parse_args()
    require(digest(a.lmp) == ENGINE, "Unexpected stock LAMMPS")
    with tempfile.TemporaryDirectory(prefix="classical-iso-") as work:
        record = measure(a, Path(work))
    print(
        save(
            a.out,
            dict(
                **record,
                engine=ENGINE,
                program=digest(__file__),
                files=digest(a.kit / "SHA256SUMS"),
            ),
        )
    )
