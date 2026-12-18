"""Controlled charge replacement in a pinned native integration fixture."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import chemistry
from chemistry import features, mapped_mol
from packed import sha
from predict import graph, load_model, predict
from train import read_json, save_json

# The Amber topology contains connectivity but not full bond orders. This explicit
# graph is specific to the pinned molecule. Verify every ID, element and bond.
GAFF_SMILES = (
    "[O:1]([H:20])[C:2]([H:3])([C:18]([H:19])([H:21])[H:22])"
    "[n:4]1[c:5]([C:6]([H:23])([H:24])[H:25])[n:7][c:8]2"
    "[c:9]([N:10]([H:11])[H:12])[n:13][c:14]([C:15]([H:26])([H:27])[H:28])"
    "[n:16][c:17]21"
)
OPLS_SMILES = (
    "[C:1]([H:2])([H:3])([H:4])[C:5](=[O:6])[N:7]([H:8])"
    "[C:9]([H:10])([C:11]([H:12])([H:13])[H:14])[C:15](=[O:16])[N:17]([H:18])"
    "[C:19]([H:20])([C:21]([H:22])([H:23])[H:24])[C:25](=[O:26])[N:27]([H:28])"
    "[C:29]([H:30])([H:31])[H:32]"
)
BODY = """thermo 1
thermo_style custom step pe ebond eangle edihed eimp evdwl ecoul
thermo_modify norm no format float %.17g
timestep 0.2
fix integrate all nve
dump frames all custom 1 trajectory.dump id x y z fx fy fz
dump_modify frames sort id format float %.17g
run 0
run 5
"""
TOL = np.array([1e-6 / 4.184, 1e-5 / 41.84])


def input_data(molpy_root, golden):
    source = molpy_root / "crates/molrs/src/io/amber/testdata/prmtop"
    topology = source / golden["native_topology"]["file"]
    coords = source / golden["coordinates"]["file"]
    if (
        sha(topology) != golden["native_topology"]["sha256"]
        or sha(coords) != golden["coordinates"]["sha256"]
    ):
        raise ValueError("GAFF2 identity mismatch")
    field, frame = mp.io.amber.AmberPrmtopForcefieldReader().read_system(topology)
    frame.coords = mp.io.read_inpcrd(coords).coords
    frame.box = None
    for style in field.get_styles("pair"):
        style.set(cutoff=1000.0)
    mol = mapped_mol(GAFF_SMILES)
    g = features(mol)
    atoms = frame["atoms"]
    z = [atom["atomic_number"] for atom in mol.atoms]
    np.testing.assert_array_equal(atoms["id"], np.arange(1, 29))
    np.testing.assert_array_equal(atoms["atomic_number"], z)
    if abs(sum(atoms["charge"]) - chemistry.net_charge(mol)) > 1e-5:
        raise ValueError(
            f"GAFF2 net charge {sum(atoms['charge'])} inconsistent with formal charge"
        )
    original_bonds = zip(frame["bonds"]["atomi"], frame["bonds"]["atomj"], strict=True)
    if sorted(sorted(t) for t in original_bonds) != sorted(sorted(t) for t in g["pairs"]):
        raise ValueError("GAFF2 bonds")
    return field, frame, graph(z, g), chemistry.distance_matrix(mol)


def opls_data(molpy_root, golden):
    source = molpy_root / "crates/molrs/src/io/gromacs/testdata"
    topology = source / golden["native_topology"]["file"]
    coords = source / golden["coordinates"]["file"]
    if (
        sha(topology) != golden["native_topology"]["sha256"]
        or sha(coords) != golden["coordinates"]["sha256"]
    ):
        raise ValueError("OPLS-AA identity mismatch")
    field, frame = mp.io.gromacs.GromacsTopForcefieldReader().read_system(topology)
    frame.coords = mp.io.read_gro(coords).coords
    frame.box = None
    for style in field.get_styles("pair"):
        style.set(cutoff=1000.0)
    mol = mapped_mol(OPLS_SMILES)
    mol.coords = frame.coords
    mp.perceive.assign_stereo(mol)
    g = features(mol)
    atoms = frame["atoms"]
    z = [a["atomic_number"] for a in mol.atoms]
    np.testing.assert_array_equal([mp.Element.by_symbol(t[0]).z for t in atoms["name"]], z)
    if abs(sum(atoms["charge"]) - chemistry.net_charge(mol)) > 1e-8:
        raise ValueError("OPLS-AA net charge")
    links = zip(frame["bonds"]["atomi"], frame["bonds"]["atomj"], strict=True)
    if sorted(sorted(t) for t in links) != sorted(sorted(t) for t in g["pairs"]):
        raise ValueError("OPLS-AA bonds")
    for i, atom in enumerate(mol.atoms):
        atom["atom_map"] = i + 1
    return (
        field,
        frame,
        graph(z, g),
        chemistry.distance_matrix(mol),
        mp.io.smiles.write_smiles(
            mol, canonical=True, hydrogens="organic_subset", include_stereo=True
        ),
    )


def check(expected, actual):
    e, f = expected
    a, b = actual
    error = np.array([abs(a - e), np.max(np.abs(np.asarray(f) - np.asarray(b)))])
    if not (error <= TOL).all():
        raise ValueError(f"Energy or force mismatch {error}")
    return error


def analytical_delta(x, old, new, separation, dielectric, one_four=0.5):
    r = x[:, None] - x[None]
    d = np.linalg.norm(r, axis=2)
    np.fill_diagonal(d, np.inf)
    scale = np.where(separation >= 4, 1.0, np.where(separation == 3, one_four, 0.0))
    pair = (np.outer(new, new) - np.outer(old, old)) * scale * (332.06371 / dielectric) / d
    return pair.sum() / 2, ((pair / d**2)[:, :, None] * r).sum(1)


def trajectory(folder, field, frame, q, lmp, write_table):
    folder.mkdir()
    mp.io.write_lammps_inputs(folder, frame=frame, forcefield=field, units="real", body=BODY)
    path = folder / "system.in"
    text = path.read_text()
    dielectric = float(
        next(s.split()[1] for s in text.splitlines() if s.startswith("dielectric "))
    )
    if write_table:
        (folder / "charges.in").write_text(
            "".join(f"set atom {i + 1} charge {v:.17g}\n" for i, v in enumerate(q))
        )
        if text.count("read_data system.data") != 1:
            raise ValueError("Unknown writer convention")
        path.write_text(
            text.replace("read_data system.data", "read_data system.data\ninclude charges.in")
        )
    files = {k.name: sha(k) for k in sorted(folder.iterdir())}
    if any(k.endswith((".py", ".pt", ".so")) for k in files):
        raise ValueError("Unexpected runtime input")
    r = subprocess.run(
        [lmp, "-in", "system.in", "-screen", "none"],
        cwd=folder,
        env=dict(
            HOME=str(folder),
            PATH="/usr/bin:/bin",
            OMP_NUM_THREADS="1",
            LD_LIBRARY_PATH=os.environ.get("LD_LIBRARY_PATH", ""),
        ),
        text=True,
        capture_output=True,
        timeout=60,
    )
    if r.returncode:
        path = folder / "log.lammps"
        tail = path.read_text()[-500:] if path.is_file() else ""
        raise ValueError((r.returncode, r.stdout, r.stderr, tail))
    log = mp.io.read_lammps_log(folder / "log.lammps")
    init, md = (run.thermo for run in log.runs)
    np.testing.assert_equal(init["PotEng"][0], md["PotEng"][0])
    np.testing.assert_array_equal(md["Step"], np.arange(6))
    x0 = frame.coords.copy()
    old = np.array(frame["atoms"]["charge"], copy=True)
    frame["atoms"]["charge"] = q
    pot = mp.ff.PotentialCompiler(field).compile(frame)
    errors = []
    with mp.io.lammps.LammpsDumpReader(folder / "trajectory.dump") as dump:
        for i, snapshot in enumerate(dump):
            if snapshot.meta["timestep"] != i:
                raise ValueError("Missing trajectory frames")
            x = snapshot.coords
            np.testing.assert_array_equal(snapshot["atoms"]["id"], np.arange(1, len(q) + 1))
            if i == 0:
                np.testing.assert_allclose(x, x0, atol=1e-12, rtol=0)
            frame.coords = x
            f = np.column_stack([snapshot["atoms"][k] for k in ("fx", "fy", "fz")])
            current = (md["PotEng"][i], f)
            if i == 0:
                start = current
            errors.append(check(pot.evaluate(frame), current))
    movement = float(np.abs(frame.coords - x0).max())
    if len(errors) != 6 or movement <= 1e-4:
        raise ValueError("Stationary or incomplete trajectory")
    frame.coords = x0
    frame["atoms"]["charge"] = old
    report = dict(
        initial=float(start[0]),
        movement_A=movement,
        inputs=files,
        max_errors=np.max(errors, axis=0).tolist(),
        steps=5,
        initial_terms={
            k: float(md[k][0])
            for k in ("E_bond", "E_angle", "E_dihed", "E_impro", "E_vdwl", "E_coul")
        },
    )
    return report, start, dielectric


def run(molpy_root, checkpoint, folder, lmp):
    source = Path(__file__).resolve().parents[1] / "fixtures/native_forcefield_sp.json"
    refs = read_json(source)
    try:
        input_data(molpy_root, refs["GAFF2"])
    except ValueError as error:
        if not str(error).startswith("GAFF2 net charge"):
            raise
        rejected = str(error)
    else:
        raise ValueError("Unexpected GAFF2 fixture")
    golden = refs["OPLS-AA"]
    field, frame, g, separation, smiles = opls_data(molpy_root, golden)
    x = frame.coords.copy()
    q0 = np.array(frame["atoms"]["charge"], copy=True)
    model, arm = load_model(checkpoint)
    original = mp.ff.PotentialCompiler(field).compile(frame).evaluate(frame)
    summary = dict(
        origin=golden["native_topology"],
        coordinates=golden["coordinates"],
        mapping=smiles,
        rejected=rejected,
        arm=arm,
        model_sha256=sha(checkpoint),
        lammps_sha256=sha(lmp),
        tolerance_kcal_angstrom=TOL.tolist(),
        baseline_vs_golden=check(
            (golden["energy_kcal_mol"], golden["forces_kcal_mol_angstrom"]), original
        ).tolist(),
    )
    folder.mkdir(parents=True, exist_ok=False)
    for mode in ("original", "identity", "direct", "project", "project_body"):
        if mode in ("original", "identity"):
            q = q0
        else:
            q = predict(model, g, torch.from_numpy(x), mode)[0].numpy()
        report, start, dielectric = trajectory(
            folder / mode, field, frame, q, lmp, mode != "original"
        )
        if mode == "original":
            base = start
        else:
            parent = summary["original"]
            for name in ("system.in.init", "system.in.settings", "system.data"):
                if parent["inputs"][name] != report["inputs"][name]:
                    raise ValueError(f"Inherited parameters changed {name}")
            for k, v in report["initial_terms"].items():
                if k != "E_coul" and abs(v - parent["initial_terms"][k]) > 1e-12:
                    raise ValueError(f"Other terms changed {k}")
            delta = (start[0] - base[0], start[1] - base[1])
            report["coulomb_difference_error"] = check(
                analytical_delta(x, q0, q, separation, dielectric), delta
            ).tolist()
            report["delta_energy"] = float(delta[0])
            report["net"] = float(q.sum())
            if mode == "identity" and max(abs(delta[0]), np.abs(delta[1]).max()) > 1e-12:
                raise ValueError("Identity override changed the system")
        summary[mode] = report
        print(mode, report["max_errors"], report.get("coulomb_difference_error"), flush=True)
    save_json(summary, folder / "checks.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("molpy_root", "checkpoint", "folder", "lmp"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.molpy_root.resolve(), args.checkpoint, args.folder.resolve(), args.lmp.resolve())
