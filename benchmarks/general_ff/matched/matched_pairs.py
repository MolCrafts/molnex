"""Vacuum cross-fragment energy and gradients using unmodified mixed-box parameters."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from periodic_verify import DIEL, electrostatic_energy
from splinter_prepare import TEMPLATES, digest, load, save

import chemistry
from chemistry import mapped_mol
from matched_source import MATCHED
from native_tables import frames

K = 332.06371 / DIEL
MODELS = ("original", "point", "cloud", "b7s", "b7e")
COMPONENTS = "58c21389ff3da1e17aca72de9a7dbfe57465aa72db52f5bf37a053efc217ba8d"
PROPERTIES = ("epsilon", "sigma", "core_e", "k_inv_A")


def box_atoms(box, name):
    a = frames.sites(mp.io.read_lammps_data(box / (name + ".data"), atom_style="full"))
    np.testing.assert_array_equal(a[:, 0], np.arange(1, 7801))
    return a


def templates(folder, *, models=MODELS):
    source = load(folder / "templates.json", TEMPLATES)["monomers"]
    box = folder / "box"
    cloud = load(box / "manifest.json")
    if cloud["dielectric"] != DIEL or cloud["real"] != 332.06371:
        raise ValueError("Inconsistent electrostatics units")
    if cloud["source"] != digest(box / "original.data") or cloud["engine_files"][
        "system.data"
    ] != digest(box / "cloud.data"):
        raise ValueError("Mismatched box data")
    types = load(box / "sites.json", cloud["tables"])["types"]
    inputs = load(box / "cloud.json", cloud["request"])
    data = {key: box_atoms(box, key) for key in models}
    sets = {}
    for t in inputs["templates"]:
        mol = mapped_mol(t["smiles"])
        key = mp.io.smiles.write_smiles(
            mol, canonical=True, hydrogens="organic_subset", include_stereo=True
        )
        if key in sets:
            raise ValueError("Duplicate template")
        ids = np.array(t["reference_ids"]) - 1
        meta = []
        for a, row in enumerate(ids):
            site = {k: float(v[row, 3]) for k, v in data.items()}
            k = int(data["cloud"][row, 2])
            spec = types[str(k)]
            for name, v in data.items():
                if name != "cloud" and v[row, 2] != spec["base"]:
                    raise ValueError("Broken type mapping")
                np.testing.assert_array_equal(
                    v[row, [0, 1, 4, 5, 6]], data["original"][row, [0, 1, 4, 5, 6]]
                )
            if (
                not site["point"] == site["cloud"] == spec["q_e"]
                or inputs["atom_types"][str(spec["base"])] != mol.atoms[a]["atomic_number"]
            ):
                raise ValueError("Inconsistent identity, sites or charges")
            meta.append(dict(site, type=k, **{name: spec[name] for name in PROPERTIES}))
        for model in models:
            if abs(sum(v[model] for v in meta) - chemistry.net_charge(mol)) > 1e-9:
                raise ValueError("Molecular net charge changed")
        sets[key] = (mol, t["name"], meta)
    groups = {}
    for tag, entries in source.items():
        groups[tag] = {}
        for label, row in entries.items():
            if row["single"]:
                continue
            graph = mapped_mol(row["smiles"])
            key = mp.io.smiles.write_smiles(
                graph, canonical=True, hydrogens="organic_subset", include_stereo=True
            )
            if key not in sets:
                continue
            if row["z"] != [a["atomic_number"] for a in graph.atoms]:
                raise ValueError("Source atom order")
            mol, name, meta = sets[key]
            orders = mp.perceive.perceive_atom_mappings(graph, mol, max_matches=1000)
            if (
                not orders
                or len(orders) == 1000
                or any(len(set(v)) != len(meta) for v in orders)
            ):
                raise ValueError("Invalid chemical correspondence")
            mapped = [meta[i] for i in orders[0]]
            if any([meta[i] for i in order] != mapped for order in orders):
                raise ValueError("A symmetry operation changes parameters")
            groups[tag][label] = dict(
                template=name, permutations=len(orders), order=list(orders[0]), atoms=mapped
            )
    if set(groups["prot"]) != {"CCO"} or set(groups["lig"]) != {"CCO", "COC", "CCxdOXyOmY"}:
        raise ValueError("Matched template set changed")
    return groups


def price(atoms, n, x, *, models=MODELS):
    pos = torch.tensor(x, dtype=torch.double, requires_grad=True)
    ra = pos[:, :n, None, :]
    rb = pos[:, None, n:, :]
    r = torch.linalg.vector_norm(ra - rb, dim=-1)
    if r.min().item() <= 0.55 or r.max().item() >= 30.0:
        raise ValueError("Outside separation interval")
    i = torch.arange(n).repeat_interleave(len(atoms) - n)
    j = torch.arange(n, len(atoms)).repeat(n)
    d = r.reshape(len(x), -1)

    def col(key):
        return torch.tensor([a[key] for a in atoms], dtype=torch.double)

    sig = col("sigma")
    eps = col("epsilon")
    sigma = (sig[i] + sig[j]) * 0.5
    epsilon = torch.sqrt(eps[i] * eps[j])

    def raw(t):
        a = (sigma / t) ** 6
        return 4.0 * epsilon * (a * a - a)

    lj = torch.where(d < 10.0, raw(d) - raw(10.0), 0.0).sum(1)
    sites = torch.stack([col(key) for key in ("point", "core_e", "k_inv_A")], dim=1)
    cp = electrostatic_energy(d, sites[i], sites[j]).sum(1)
    results = dict(lj=lj, correction=cp, minimum=d.min(dim=1).values)
    for key in models:
        q = col(key)
        fixed = (K * q[i] * q[j] / d).sum(dim=1)
        elec = fixed + cp if key == "cloud" else fixed
        total = elec + lj
        forces = -torch.autograd.grad(total.sum(), pos, retain_graph=True)[0]
        np.testing.assert_allclose(forces.sum(dim=1).numpy(), 0.0, rtol=0, atol=1e-9)
        results[key] = total
        results[key + "_elec"] = elec
        results[key + "_force"] = forces
    if not all(torch.isfinite(v).all() for v in results.values()):
        raise ValueError("Nonfinite score")
    return {k: v.detach().numpy() for k, v in results.items()}


def run(root):
    folder = root / "source"
    meta = load(folder / "components.json", COMPONENTS)
    mapping = templates(folder)
    save(mapping, root / "analysis/mapping.json")
    checks = []
    for k, (a, b, count) in MATCHED.items():
        active = mapping["prot"][a]["atoms"]
        atoms = active + mapping["lig"][b]["atoms"]
        with np.load(folder / f"blocks/{k}.npz") as f:
            x = f["coords"]
            reference = np.asarray(meta["blocks"][str(k)]).reshape(count, 4, 5)
            np.testing.assert_array_equal(reference[:, 2, 1], f["meta"][:, 2])
            np.testing.assert_array_equal(reference[:, 0, 1], f["meta"][:, 3])
            np.testing.assert_allclose(
                reference[:, :, 0], reference[:, :, 1:].sum(axis=2), rtol=0, atol=1e-7
            )
            if len(x) != count:
                raise ValueError("Frame mismatch")
            scores = price(atoms, len(active), x)
            y = x.copy()
            y[:, :, 0] += 8.0
            y = y[:, :, [2, 0, 1]]
            repeat = price(atoms, len(active), y)
            gap = max(
                float(np.max(abs(v - repeat[key]))) for key, v in scores.items() if v.ndim == 1
            )
            force_gap = max(
                float(np.max(abs(v[:, :, [2, 0, 1]] - repeat[key])))
                for key, v in scores.items()
                if v.ndim == 3
            )
            if gap >= 1e-8 or force_gap >= 1e-8:
                raise ValueError("Frame dependence")
            out = root / f"analysis/{k}.npz"
            np.savez_compressed(
                out, **scores, index=f["meta"][:, 0].astype(int), reference=reference
            )
            checks.append(
                dict(
                    block=k,
                    count=count,
                    frame_energy=gap,
                    frame_force=force_gap,
                    sha256=digest(out),
                )
            )
    save(checks, root / "analysis/records.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.root)
