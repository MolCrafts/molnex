"""Build a mixed static fixture, execute two native readers and compare energy and force."""

from __future__ import annotations

import argparse
import copy
import subprocess
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import chemistry
from chemistry import features, mapped_mol
from export_lammps import PROFILE, assign, export, layout
from native_tables import frames
from packed import sha
from predict import graph, load_model, predict, specialize
from train import save_json

KE_LAMMPS = 332.06371


def fixture(folder):
    folder.mkdir(parents=True, exist_ok=True)
    random = np.random.default_rng(137)
    sources = ["O", "CCO", "COC", "[NH4+]", "CC(=O)[O-]", "O"]
    components = []
    positions = []
    types = []
    masses = []
    elements = [1, 6, 7, 8]
    for i, smi in enumerate(sources):
        mol = mp.perceive.add_hydrogens(chemistry.read_graph(smi))
        mol.coords = chemistry.coordinates(mol, 137)
        mol = chemistry.reorder(mol, random.permutation(mol.n_atoms).tolist())
        for j, atom in enumerate(mol.atoms):
            atom["atom_map"] = j + 1
            types.append(elements.index(atom["atomic_number"]) + 1)
            masses.append(mp.Element.by_number(atom["atomic_number"]).mass)
        x = mol.coords
        positions.append(x + [6 + (i % 3) * 9, 6 + (i // 3) * 10, 8])
        components.append(
            dict(
                name=f"instance-{i}",
                smiles=mp.io.smiles.write_smiles(
                    mol, canonical=True, hydrogens="organic_subset", include_stereo=True
                ),
            )
        )
    x = np.vstack(positions)
    n = len(x)
    ids = random.permutation(n) + 1
    k = 0
    for group, pos in zip(components, positions, strict=True):
        group["ids"] = ids[k : k + len(pos)].tolist()
        k += len(pos)
    order = random.permutation(n)
    records = dict(
        id=ids, type_id=types, mass=masses, charge=np.zeros(n), x=x[:, 0], y=x[:, 1], z=x[:, 2]
    )
    frame = mp.Frame({"atoms": mp.Block({k: np.asarray(v)[order] for k, v in records.items()})})
    frame.box = mp.Box(mp.core.Cell.lengths([36.0, 36.0, 36.0]))
    raw = bytearray()
    mp.io.write_lammps_data(raw, frame, atom_style="charge")
    (folder / "input.data").write_bytes(raw)
    request = dict(
        profile=PROFILE,
        mode="direct",
        net_charge=0,
        atom_types={str(i + 1): z for i, z in enumerate(elements)},
        components=components,
    )
    for mode in ("direct", "project", "project_body"):
        save_json(dict(request, mode=mode), folder / (mode + ".json"))
    return request


def rejected(frame, valid):
    invalid = {}
    for k, v in (
        ("multipole", True),
        ("polarization", True),
        ("net_charge", 1),
        ("mode", "polarizable"),
        ("profile", "full-md"),
    ):
        invalid[k] = dict(valid, **{k: v})
    duplicate = copy.deepcopy(valid)
    duplicate["components"][0]["ids"][0] = duplicate["components"][1]["ids"][0]
    invalid["duplicate"] = duplicate
    invalid["incomplete"] = dict(valid, components=valid["components"][:-1])
    bad = copy.deepcopy(valid)
    bad["components"][0]["smiles"] = "[Na+:1]"
    invalid["element"] = bad
    out = {}
    for name, r in invalid.items():
        try:
            layout(frame, r)
        except ValueError as error:
            out[name] = str(error)
        else:
            raise AssertionError(name)
    return out


def coulomb(x, q):
    delta = mp.Box(mp.core.Cell.undefined()).pairwise_delta(x, x).transpose(1, 0, 2)
    d = mp.op.vector_lengths(delta)
    np.fill_diagonal(d, np.inf)
    if d.min() < 1e-6:
        raise ValueError("Coincident sites")
    pair = KE_LAMMPS * q[:, None] * q[None] / d
    return pair.sum() / 2, ((pair / d**2)[:, :, None] * delta).sum(1)


def native(folder, lmp, *, include=False):
    frame = mp.io.read_lammps_data(folder / "system.data")
    a = frame["atoms"]
    order = np.argsort(a["id"])
    ids = np.array(a["id"])[order]
    x = np.column_stack([a[k] for k in "xyz"])[order]
    q = np.asarray(a["charge"])[order]
    e, f = coulomb(x, q)
    script = (folder / "in.static").read_text()
    # A clean directory receives no package, checkpoint, library or Python script.
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        if include:
            data = folder.parent / "input.data"
            script = script.replace(
                "read_data system.data", "read_data system.data\ninclude charges.in"
            )
            (dest / "charges.in").write_bytes((folder / "charges.in").read_bytes())
        else:
            data = folder / "system.data"
        (dest / "system.data").write_bytes(data.read_bytes())
        (dest / "in.static").write_text(script)
        run = subprocess.run(
            [lmp, "-in", "in.static", "-log", "none"],
            cwd=dest,
            env={"PATH": "/usr/bin:/bin", "HOME": tmp, "OMP_NUM_THREADS": "1"},
            timeout=60,
            capture_output=True,
            text=True,
        )
        if run.returncode:
            raise RuntimeError(run.stdout + run.stderr)
        engine = float((dest / "energy").read_text())
        force = frames.single_dump(dest / "force", ("id", *frames.FORCE), len(ids), ids=ids)
        np.testing.assert_array_equal(ids, force[:, 0])
        delta = float(np.abs(force[:, 1:] - f).max())
        if not max(delta, abs(engine - e)) < 1e-8:
            raise ValueError((engine, e, delta))
        return dict(
            version=run.stdout.splitlines()[0],
            atoms=len(q),
            energy=engine,
            energy_error=abs(engine - e),
            max_force_error=delta,
            include=include,
        )


def check_mapping(model, frame, request):
    q, m = assign(frame, request, model)
    a = frame["atoms"]
    id_to_row = {int(k): i for i, k in enumerate(a["id"])}
    if len(m["templates"]) != 5 or len(m["instances"]) != 6:
        raise ValueError("Isomers or duplicates")
    point = []
    coords = np.column_stack([a[k] for k in "xyz"])
    for item in request["components"]:
        mol = mapped_mol(item["smiles"])
        z = [atom["atomic_number"] for atom in mol.atoms]
        g = graph(z, features(mol))
        rows = [id_to_row[k] for k in item["ids"]]
        x = torch.from_numpy(coords[rows])
        actual = predict(model, g, x, request["mode"])[0].numpy()
        point.append(float(np.abs(actual - q[rows]).max()))
        for j, key in enumerate(item["ids"]):
            b = m["atoms"][str(key)]
            inst = next(r for r in m["instances"] if r["name"] == item["name"])
            if inst["ids"][b["site"]] != key or b["input_map"] != j + 1:
                raise AssertionError("Mapping cannot be inverted")
    if max(point) > 1e-9:
        raise ValueError(point)
    reverse = dict(request, components=request["components"][::-1])
    other, _ = assign(frame, reverse, model)
    np.testing.assert_allclose(other, q, rtol=0, atol=1e-10)
    return dict(
        max_instance_error=max(point), net=float(q.sum()), templates=len(m["templates"])
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("lmp", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    folder = args.folder
    if folder.exists():
        raise FileExistsError(folder)
    model, arm = load_model(args.checkpoint)
    if arm not in ("b5", "b6"):
        raise ValueError("Expected the permanent or ion-corrected model")
    req = fixture(folder)
    frame = mp.io.read_lammps_data(folder / "input.data")
    summary = dict(engine_sha256=sha(args.lmp), rejected=rejected(frame, req))
    before = sha(folder / "input.data")
    for mode in ("direct", "project", "project_body"):
        source = folder / "input.data"
        export(source, folder / (mode + ".json"), args.checkpoint, folder / mode)
        check = check_mapping(model, frame, dict(req, mode=mode))
        check["data"] = native(folder / mode, args.lmp)
        check["include"] = native(folder / mode, args.lmp, include=True)
        summary[mode] = check
    subset = specialize(model, [1, 6, 7, 8])
    a = assign(frame, req, model)[0]
    b = assign(frame, req, subset)[0]
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    summary["subset_max_error"] = float(np.abs(a - b).max())
    if sha(folder / "input.data") != before:
        raise ValueError("Original file changed")
    save_json(summary, folder / "checks.json")
    print(summary)


if __name__ == "__main__":
    main()
