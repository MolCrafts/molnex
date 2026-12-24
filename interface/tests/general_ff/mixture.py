"""Generate and verify a 39-atom GAFF2 integration test with four unique molecules."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import chemistry
from chemistry import mapped_mol
from inherit_check import analytical_delta, check, trajectory
from overlay import FULL_PROFILE, overlay
from packed import sha
from train import read_json, save_json

MOLECULES = {"ETH": "CCO", "DME": "COC", "CAT": "[NH4+]", "ACE": "CC(=O)[O-]"}
ORDER = ("ETH", "DME", "CAT", "ACE", "ETH")
OFFSETS = ((6, 6, 6), (13, 6, 6), (8, 13, 7), (14, 13, 8), (21, 10, 10))


def build(folder, amber):
    """Prepare a reusable GAFF2 system with the MolPy typifiers and AM1-BCC model."""
    folder.mkdir(parents=True, exist_ok=False)
    config = mp.config.load_config(
        {
            "ambertools": {
                "antechamber": {"executable": str(amber / "antechamber"), "timeout": 120}
            }
        }
    )
    atd = mp.ff.typifier.AtdTypifier(parameter_set="gaff2")
    gaff = mp.ff.typifier.Gaff2Typifier(missing=mp.ff.typifier.Parmchk())
    meta = {}
    parts = {}
    with tempfile.TemporaryDirectory() as work:
        charge_model = mp.ff.charge.Am1BccModel(
            parameter_set="bcc", config=config, work_dir=work
        )
        for name, smiles in MOLECULES.items():
            mol = mp.perceive.add_hydrogens(chemistry.read_graph(smiles))
            chemistry.relax(mol, 137, method="MMFF94")
            mapped = chemistry.mapped_text(mol)
            typed = atd.typify(mol)
            net = chemistry.net_charge(mol)
            q = charge_model.assign(typed)
            if len(q) != mol.n_atoms or not np.isfinite(q).all():
                raise ValueError("Incomplete AM1-BCC charges")
            # Project the rounded Mulliken populations to the required integer net charge.
            shift = float((net - q.sum()) / len(q))
            if abs(shift) > 0.001:
                raise ValueError("Check initial reference charges")
            for atom, value in zip(typed.atoms, q + shift, strict=True):
                atom["charge"] = float(value)
            part = gaff.typify(typed).to_frame()
            np.testing.assert_array_equal(
                part["atoms"]["atomic_number"], chemistry.numbers(mol)
            )
            np.testing.assert_array_equal(part.coords, mol.coords)
            np.testing.assert_array_equal(part["atoms"]["charge"], q + shift)
            if abs(part["atoms"]["charge"].sum() - net) > 1e-12:
                raise ValueError("Non-integer component")
            loc = folder / name
            loc.mkdir()
            (loc / "mapped.smi").write_text(mapped + "\n")
            meta[name] = dict(
                net=net,
                initial=float(q.sum()),
                correction_per_atom=shift,
                types=part["atoms"]["type"].tolist(),
            )
            parts[name] = part

    copies = []
    for i, (name, offset) in enumerate(zip(ORDER, OFFSETS, strict=True), 1):
        part = parts[name].copy()
        part.coords = part.coords + np.asarray(offset)
        part["atoms"]["mol_id"] = np.full(part["atoms"].n_rows, i, dtype=np.uint64)
        copies.append(part)
    frame = mp.Frame.concat(copies)
    frame["atoms"]["id"] = np.arange(1, frame["atoms"].n_rows + 1, dtype=np.uint64)
    expected = dict(atoms=39, bonds=34, angles=54, dihedrals=36, impropers=1)
    if any(k not in frame or frame[k].n_rows != v for k, v in expected.items()):
        raise ValueError("Unexpected GAFF2 mixture topology")
    np.testing.assert_array_equal(
        mp.Topology.from_frame(frame).connected_components() + 1, frame["atoms"]["mol_id"]
    )
    root = folder / "whole.mrec"
    mp.io.write_mrec(root, frame=frame, forcefield=gaff.forcefield())
    record = mp.io.mrec.MrecFile(root)
    restored = record.frame()
    if set(restored.keys()) != set(frame.keys()) or record.forcefield() is None:
        raise ValueError("Incomplete molecular record")
    for block in frame.keys():
        for key in frame[block].keys():
            np.testing.assert_array_equal(frame[block][key], restored[block][key])
    save_json(dict(molecules=meta, files=source_hashes(folder)), folder / "corrections.json")


def source_hashes(folder):
    return {
        p.relative_to(folder).as_posix(): sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p != folder / "corrections.json"
    }


def request(source, native, frame):
    atoms = mp.io.read_lammps_data(native, atom_style="full")["atoms"]
    z = frame["atoms"]["atomic_number"]
    np.testing.assert_array_equal(atoms["id"], np.arange(1, len(z) + 1))
    types = {}
    for i, v in zip(atoms["type_id"], z, strict=True):
        if types.setdefault(str(i), int(v)) != v:
            raise ValueError("Inconsistent typing")
    components = []
    separation = np.full((len(z), len(z)), np.inf)
    start = 0
    for i, name in enumerate(ORDER):
        smiles = (source / name / "mapped.smi").read_text().strip()
        mol = mapped_mol(smiles)
        end = start + mol.n_atoms
        np.testing.assert_array_equal(z[start:end], [a["atomic_number"] for a in mol.atoms])
        separation[start:end, start:end] = chemistry.distance_matrix(mol)
        components.append(
            dict(name=f"{name}-{i + 1}", smiles=smiles, ids=list(range(start + 1, end + 1)))
        )
        start = end
    if start != 39 or start != len(z):
        raise ValueError("Unexpected fixture")
    return dict(
        profile=FULL_PROFILE, components=components, net_charge=0, atom_types=types
    ), separation


def verify(source, model, work, lmp):
    if (source / "whole.mrec").is_dir():
        proof = read_json(source / "corrections.json")
        if proof["files"] != source_hashes(source):
            raise ValueError("Changed molecular record")
        record = mp.io.mrec.MrecFile(source / "whole.mrec")
        frame = record.frame()
        field = record.forcefield().to_forcefield()
        provenance = dict(molpy_record=sha(source / "corrections.json"))
    else:
        # Pinned Amber topology and coordinates are read-only historical inputs.
        field, frame = mp.io.amber.AmberPrmtopForcefieldReader().read_system(
            source / "whole.parm7"
        )
        frame.coords = mp.io.read_inpcrd(source / "whole.rst7").coords
        provenance = dict(
            amber_topology=sha(source / "whole.parm7"), coordinates=sha(source / "whole.rst7")
        )
    frame.box = None
    for style in field.get_styles("pair"):
        style.set(cutoff=1000.0)
    work.mkdir(parents=True, exist_ok=False)
    old = work / "original"
    x = frame.coords.copy()
    q0 = frame["atoms"]["charge"].copy()
    baseline, initial, dielectric = trajectory(old, field, frame, q0, lmp, False)
    summary = dict(
        original=baseline,
        **provenance,
        model=sha(model),
        lmp=sha(lmp),
    )
    req, separation = request(source, old / "system.data", frame)
    for mode in ("identity", "direct", "project", "project_body"):
        if mode == "identity":
            q = q0
        else:
            config = work / (mode + ".json")
            save_json(dict(req, mode=mode), config)
            dest = work / mode
            overlay(old / "system.data", config, model, dest)
            manifest = read_json(dest / "manifest.json")
            if manifest["inferences"] != 4 or manifest["molecules"] != 5:
                raise ValueError("Incorrect template counts")
            q = mp.io.read_lammps_data(dest / "system.data")["atoms"]["charge"].copy()
        report, start, _ = trajectory(work / (mode + "-include"), field, frame, q, lmp, True)
        for name in ("system.in.init", "system.in.settings", "system.data"):
            if baseline["inputs"][name] != report["inputs"][name]:
                raise ValueError(name)
        for k, v in report["initial_terms"].items():
            if k != "E_coul" and abs(v - baseline["initial_terms"][k]) > 1e-11:
                raise ValueError("Changed non-electrostatic energy")
        change = (start[0] - initial[0], start[1] - initial[1])
        reference = analytical_delta(x, q0, q, separation, dielectric, one_four=1 / 1.2)
        report["coulomb_difference_error"] = check(reference, change).tolist()
        report["net"] = float(q.sum())
        report["delta_energy"] = float(change[0])
        if mode == "identity":
            if max(abs(change[0]), np.abs(change[1]).max()) > 1e-12:
                raise ValueError("Identity test failed")
        else:
            for name in ("system.in.init", "system.in.settings", "system.in"):
                shutil.copyfile(old / name, dest / name)
            subprocess.run(
                [lmp, "-in", "system.in", "-screen", "none"],
                cwd=dest,
                env=dict(
                    PATH="/usr/bin:/bin",
                    HOME=str(dest),
                    OMP_NUM_THREADS="1",
                    LD_LIBRARY_PATH=os.environ.get("LD_LIBRARY_PATH", ""),
                ),
                check=True,
                timeout=90,
            )
            logs = [
                mp.io.read_lammps_log(folder / "log.lammps").runs[1].thermo
                for folder in (work / (mode + "-include"), dest)
            ]
            np.testing.assert_allclose(logs[0]["PotEng"], logs[1]["PotEng"], atol=1e-9, rtol=0)
            if (dest / "trajectory.dump").read_bytes() != (
                work / (mode + "-include") / "trajectory.dump"
            ).read_bytes():
                raise ValueError("Reader paths diverged")
            report["identical_trajectory"] = True
        summary[mode] = report
        print(mode, report["max_errors"], report["coulomb_difference_error"], report["net"])
    save_json(summary, work / "checks.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "checkpoint", "work", "lmp"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--build",
        type=Path,
        help=(
            "Path to AmberTools bin for MolPy's AM1 population calculation. "
            "Omit to reuse the prepared record."
        ),
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.build:
        build(args.source.resolve(), args.build.resolve())
    verify(
        args.source.resolve(),
        args.checkpoint.resolve(),
        args.work.resolve(),
        args.lmp.resolve(),
    )
