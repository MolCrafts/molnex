"""Check native GAFF2 and OPLS-AA through MolNex and an independent LAMMPS MD run.

Run from a MolNex environment with a built local MolPy checkout::

    python interface/tests/native_forcefield_md.py --molpy-root ../molpy --lammps lmp

LAMMPS needs MOLECULE and EXTRA-MOLECULE. Pass --output-dir to retain the
decks, log and trajectory. GAFF2 DMA and OPLS-AA ACE-ALA-ALA-NME are isolated,
unconstrained molecules. The cutoff (1000 Å) exceeds all distances. Each native
file supplies its own 1–4 scales, pair mixing and torsions. Atoms start at rest.

fixtures/native_forcefield_sp.json holds independent single-point potentials
and Cartesian forces at the supplied native coordinates, with both input
hashes. Generated with OpenMM 8.6.1 Reference by reading the original files
through AmberPrmtopFile + AmberInpcrdFile and GromacsTopFile + GromacsGroFile.
For both, createSystem used NoCutoff, constraints=None, rigidWater=False and
removeCMMotion=False. getState(getEnergy=True, getForces=True) provided the
values in kcal/mol and kcal/(mol Å).

For the AMBER oracle, charges in NonbondedForce were multiplied by
18.2223 / sqrt(138.93545764438198 * 10 / 4.184) and exception charge products
by its square. This selects sander's charge constant in place of OpenMM's.
PeriodicTorsionForce phases within 0.004 rad of ±π were set to signed π,
matching sander's prmtop convention. The OPLS-AA oracle used the native file
as read. MolPot computes the effect of a 3% change to a shared bond coefficient
using its harmonic kernel and autograd; recompiling the edited native field
must give the same change in total energy and Cartesian forces. After restoring
the coefficient we pass the reader's frame and field directly to MolPy I/O.
A fresh Python -I process loads only MolPy to reconstruct the potential,
generate the deck, and evaluate the six LAMMPS snapshots after the run.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ENERGY_TOL_KJ_MOL = 1e-6
FORCE_TOL_KJ_MOL_NM = 1e-5
KCAL_TO_KJ = 4.184
STEPS = 5


def read_fixture(mp, root, family, golden):
    io = root / "crates/molrs/src/io"
    if family == "GAFF2":
        base = io / "amber/testdata/prmtop"
        reader = mp.io.amber.AmberPrmtopForcefieldReader()
        coord_reader = mp.io.read_inpcrd
    else:
        base = io / "gromacs/testdata"
        reader = mp.io.gromacs.GromacsTopForcefieldReader()
        coord_reader = mp.io.read_gro
    for key in ("native_topology", "coordinates"):
        path = base / golden[key]["file"]
        with path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != golden[key]["sha256"]:
            raise ValueError(
                f"{path} does not match the {family} native reference (SHA-256 {actual})"
            )
    field, frame = reader.read_system(base / golden["native_topology"]["file"])
    coords = coord_reader(base / golden["coordinates"]["file"])
    # The coordinate file supplies the positions. This fixture uses vacuum.
    frame.coords = coords.coords
    frame.box = None
    for style in field.get_styles("pair"):
        style.set(cutoff=1000.0)
    return frame, field


def assert_physics(expected, actual, label):
    energy, force = actual
    expected_energy, expected_force = expected
    delta = np.array(
        [
            abs(energy - expected_energy) * KCAL_TO_KJ,
            np.max(abs(force - expected_force)) * KCAL_TO_KJ * 10,
        ]
    )
    if not np.all(delta <= [ENERGY_TOL_KJ_MOL, FORCE_TOL_KJ_MOL_NM]):
        raise AssertionError(f"{label}: |ΔE|, max|ΔF| = {delta} (kJ/mol, kJ/mol/nm)")
    return delta


def run_record(mp, path, lammps):
    """Child process: the .mrec is its only molecular input."""
    out = path.parent
    record = mp.io.mrec.MrecFile(path)
    loaded = record.frame()
    loaded_field = record.forcefield().to_forcefield()
    loaded_potential = mp.ff.PotentialCompiler(loaded_field).compile(loaded)
    body = f"""thermo 1
thermo_style custom step pe
thermo_modify norm no format float %.17g
timestep 0.2
fix integrate all nve
dump frames all custom 1 trajectory.dump id x y z fx fy fz
dump_modify frames sort id format float %.17g
run 0
run {STEPS}"""
    paths = mp.io.write_lammps_inputs(
        out, frame=loaded, forcefield=loaded_field, units="real", body=body
    )
    proc = subprocess.run(
        [lammps, "-in", paths["input"].name], cwd=out, capture_output=True, text=True
    )
    if proc.returncode:
        raise RuntimeError(f"LAMMPS failed for {path}\n{proc.stdout}\n{proc.stderr}")
    states = []
    with mp.io.lammps.LammpsDumpReader(out / "trajectory.dump") as trajectory:
        for snap in trajectory:
            loaded.coords = snap.coords
            energy, forces = loaded_potential.evaluate(loaded)
            states.append([snap.meta["timestep"], energy, forces.tolist()])
    if {"molpot", "molix", "molrep", "molzoo"} & sys.modules.keys():
        raise AssertionError("MolNex imported during record reload")
    return states


def check_bond_edit(mp, frame, field, baseline):
    """Check a live edit against the sum over all instances of its bond type."""
    import torch

    from molpot.potentials import BondHarmonic

    bonds = frame["bonds"]
    labels = np.asarray(bonds["type"])
    label, count = Counter(labels).most_common(1)[0]
    assert count > 1, "fixture must exercise shared bond parameters"
    row = field.get_style("bond", "harmonic").get_type_by_name(label)
    k = row.params["k"]
    delta_k = 0.03 * k
    affected = labels == label
    ends = np.column_stack([bonds[name][affected] for name in ("atomi", "atomj")])
    pos = torch.tensor(frame.coords, requires_grad=True)
    bond_coords = pos[torch.as_tensor(ends, dtype=torch.long)]
    delta_energy = (
        BondHarmonic()
        .term_energy(bond_coords, pos.new_tensor(delta_k), pos.new_tensor(row.params["r0"]))
        .sum()
    )
    (gradient,) = torch.autograd.grad(delta_energy, pos)
    expected = delta_energy.detach().item(), -gradient.numpy()
    assert expected[0] > 1e-3, "fixture does not respond to this bond edit"

    try:
        row.set(k=k + delta_k)
        energy, forces = mp.ff.PotentialCompiler(field).compile(frame).evaluate(frame)
        residual = assert_physics(
            expected, (energy - baseline[0], forces - baseline[1]), f"MolPot Δk for {label}"
        )
    finally:
        row.set(k=k)
    restored_energy, restored_forces = mp.ff.PotentialCompiler(field).compile(frame).evaluate(frame)
    np.testing.assert_equal(restored_energy, baseline[0])
    np.testing.assert_array_equal(restored_forces, baseline[1])
    return label, count, residual


def check_family(mp, root, family, golden, lammps, out):
    frame, field = read_fixture(mp, root, family, golden)
    native_potential = mp.ff.PotentialCompiler(field).compile(frame)
    baseline = native_potential.evaluate(frame)
    oracle_delta = assert_physics(
        (golden["energy_kcal_mol"], np.asarray(golden["forces_kcal_mol_angstrom"])),
        baseline,
        f"{family} input file vs OpenMM golden",
    )
    label, count, edit_delta = check_bond_edit(mp, frame, field, baseline)
    path = out / "system.mrec"
    mp.io.write_mrec(path, frame=frame, forcefield=field)
    child = subprocess.run(
        [
            sys.executable,
            "-I",
            str(Path(__file__).resolve()),
            "--molpy-root",
            str(root),
            "--reload-record",
            str(path),
            "--lammps",
            lammps,
        ],
        capture_output=True,
        text=True,
    )
    if child.returncode:
        raise RuntimeError(f"record subprocess failed for {family}\n{child.stdout}\n{child.stderr}")
    reloaded = json.loads(child.stdout)
    np.testing.assert_array_equal([step for step, _, _ in reloaded], np.arange(STEPS + 1))
    log = mp.io.read_lammps_log(out / "log.lammps")
    zero, dynamics = (run.thermo for run in log.runs)
    assert zero["Step"].tolist() == [0], "LAMMPS did not run its initial single point"
    np.testing.assert_array_equal(dynamics["Step"], np.arange(STEPS + 1))
    np.testing.assert_equal(zero["PotEng"][0], dynamics["PotEng"][0])

    initial_xyz = frame.coords.copy()
    worst = {name: np.zeros(2) for name in ("MolPy .mrec reload", "LAMMPS")}
    with mp.io.lammps.LammpsDumpReader(out / "trajectory.dump") as trajectory:
        for step, snap in enumerate(trajectory):
            assert snap.meta["timestep"] == step
            atoms = snap["atoms"]
            np.testing.assert_array_equal(atoms["id"], np.arange(1, len(initial_xyz) + 1))
            xyz = snap.coords
            if step == 0:
                np.testing.assert_allclose(xyz, initial_xyz, atol=1e-12, rtol=0)
            frame.coords = xyz
            src_energy, src_force = native_potential.evaluate(frame)
            loaded_energy, loaded_forces = reloaded[step][1], np.asarray(reloaded[step][2])
            message = f"{family} step {step}, .mrec reload"
            np.testing.assert_equal(loaded_energy, src_energy, err_msg=message)
            np.testing.assert_array_equal(loaded_forces, src_force, err_msg=message)
            results = {
                "MolPy .mrec reload": (loaded_energy, loaded_forces),
                "LAMMPS": (
                    dynamics["PotEng"][step],
                    np.column_stack([atoms[key] for key in ("fx", "fy", "fz")]),
                ),
            }
            for name, (energy, force) in results.items():
                delta = assert_physics(
                    (src_energy, src_force), (energy, force), f"{family} step {step} {name}"
                )
                worst[name] = np.maximum(worst[name], delta)
        assert snap.meta["timestep"] == STEPS, "incomplete MD trajectory"
        assert np.max(abs(xyz - initial_xyz)) > 1e-4, "stationary trajectory"

    print(f"{family} | {len(initial_xyz)} atoms | {log.version} | {STEPS} NVE steps at 0.2 fs")
    print(f"  Initial LAMMPS potential energy {zero['PotEng'][0]:.14g} kcal/mol")
    for name, (e, f) in {
        "OpenMM native-file single point": oracle_delta,
        f"MolPot +3% k on {label} ({count} bonds), change vs native": edit_delta,
        **worst,
    }.items():
        print(f"  {name}: max |ΔE| = {e:.3g} kJ/mol, max |ΔF| = {f:.3g} kJ/(mol nm)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--molpy-root", type=Path, default=Path("../molpy"))
    parser.add_argument(
        "--lammps", default=os.environ.get("LMP") or "lmp", help="LAMMPS executable path or name"
    )
    parser.add_argument("--output-dir", type=Path, help="retain generated decks and trajectories")
    parser.add_argument("--reload-record", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.molpy_root.resolve()
    local_package = root / "molpy/python"
    sys.path.insert(0, str(local_package))
    import molpy as mp
    from molpy import _core

    for module in (mp, _core):
        if not Path(module.__file__).resolve().is_relative_to(local_package):
            parser.error(f"expected MolPy built from {root}, imported {module.__file__}")
    lammps = shutil.which(args.lammps)
    if not lammps:
        parser.exit(77, f"LAMMPS executable not found: {args.lammps}\n")
    if args.reload_record is not None:
        print(json.dumps(run_record(mp, args.reload_record, lammps)))
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    print(f"MolPy {mp.__version__} at {root}")
    location = (
        contextlib.nullcontext(args.output_dir)
        if args.output_dir
        else tempfile.TemporaryDirectory(prefix="molnex-native-md-")
    )
    golden_file = Path(__file__).parent / "fixtures" / "native_forcefield_sp.json"
    golden = json.loads(golden_file.read_text())
    with location as directory:
        for family in ("GAFF2", "OPLS-AA"):
            output = Path(directory).resolve() / family.lower()
            output.mkdir(parents=True, exist_ok=True)
            check_family(mp, root, family, golden[family], str(Path(lammps).resolve()), output)


if __name__ == "__main__":
    main()
