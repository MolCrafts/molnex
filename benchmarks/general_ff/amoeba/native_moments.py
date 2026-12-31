"""Export a small, explicit class of permanent electrostatic component tables.

No simulation code is called here. The target is the AMOEBA implementation
in 22 Jul 2025 Update 4. No bonded or dispersion parameters are supplied.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from torch.nn.functional import linear

from axes import BISECT, ZX
from chemistry import features, mapped_mol
from native_tables import frames
from network import group_mean
from packed import sha
from predict import axes_for, graph, load_model
from train import read_json, save_json

PROFILE = "lammps-bent-xh2-electrostatics-v1"
RESPONSE = {
    "source": "lammps/22Jul2025-update4/amoeba_water.prm",
    "alpha_A3": {"O": 0.837, "H": 0.496},
    "thole": 0.390,
}
SPECIES = {"H2O": ("O", 8, 15.995), "H2S": ("S", 16, 32.06)}
Q_ONLY = """pair_style coul/cut 14.0
pair_coeff * *
special_bonds coul 0 0 0
"""
POLAR_HEADER = """fix kind all property/atom i_amtype ghost yes
fix classification all property/atom i_amgroup d_redID d_pval ghost yes
fix orientation all property/atom i_polaxe d2_xyzaxis 3
"""
TERMS = {
    "vdwtype": "BUFFERED-14-7",
    "radiusrule": "CUBIC-MEAN",
    "radiustype": "R-MIN",
    "radiussize": "DIAMETER",
    "epsilonrule": "HHG",
    "dielectric": "1.0",
    "polarization": "MUTUAL",
    "mpole-12-scale": "0",
    "mpole-13-scale": "0",
    "polar-12-scale": "0",
    "polar-13-scale": "0",
    "polar-12-intra": "0",
    "polar-13-intra": "0",
    "direct-11-scale": "0",
    "mutual-11-scale": "1",
}
INTERMOLECULAR = {
    **TERMS,
    "mpole-14-scale": "0",
    "mpole-15-scale": "0",
    "polar-14-scale": "0",
    "polar-14-intra": "0",
    "polar-15-intra": "0",
}


def validate(request):
    if (
        not isinstance(request, dict)
        or request.get("profile") != PROFILE
        or set(request) != {"profile", "components", "electrostatics", "response"}
    ):
        raise ValueError("Expected a bent XH2 component request")
    spec = request["electrostatics"]
    if (
        not isinstance(spec, dict)
        or set(spec) != {"permanent_rank", "polarization", "penetration"}
        or type(spec["permanent_rank"]) is not int
        or spec["permanent_rank"] not in (0, 1, 2)
        or spec["penetration"] is not False
        or type(spec["polarization"]) is not bool
    ):
        raise ValueError("Unsupported electrostatics")
    entries = request["components"]
    if not isinstance(entries, list) or not 2 <= len(entries) <= 16:
        raise ValueError("Expected 2 to 16 molecules in a finite cluster")
    for row in entries:
        if (
            not isinstance(row, dict)
            or set(row) != {"species", "xyz_A"}
            or row["species"] not in SPECIES
        ):
            raise ValueError("Unsupported molecule")
        arr = np.asarray(row["xyz_A"])
        if (
            arr.shape != (3, 3)
            or arr.dtype.kind not in "if"
            or not np.isfinite(arr).all()
            or np.max(abs(arr)) > 1e4
        ):
            raise ValueError("Expected finite ordered XYZ coordinates in angstrom")
        space = mp.Box(mp.core.Cell.undefined())
        points = arr.astype(float)
        u, v = space.bond_lengths(points, [(0, 1), (0, 2)])
        low, high = (0.7, 1.3) if row["species"] == "H2O" else (1.1, 1.6)
        if not (
            low < u < high
            and low < v < high
            and abs(space.bond_angle_components(points, [(1, 0, 2)])[1][0]) < 0.85
        ):
            raise ValueError("Invalid XH2 geometry or frame")
    kinds = list(dict.fromkeys(r["species"] for r in entries))
    if spec["polarization"]:
        if kinds != ["H2O"] or request["response"] != RESPONSE:
            raise ValueError("Require the explicitly inherited water response")
    elif request["response"] is not None:
        raise ValueError("Unused response parameters")
    x = np.concatenate([r["xyz_A"] for r in entries]).astype(float)
    d = space.pairwise_distances(x, x)
    groups = np.arange(len(x)) // 3
    if d.max() >= 10 or d[groups[:, None] != groups[None]].min() < 1.1:
        raise ValueError("Intermolecular distances outside finite-cluster scope")
    return spec["permanent_rank"], spec["polarization"], kinds


def molecule(name):
    symbol, z, _ = SPECIES[name]
    mol = mapped_mol(f"[{symbol}:1]([H:2])[H:3]")
    return graph([z, 1, 1], features(mol))


@torch.inference_mode()
def moment_rows(model, name, rank):
    """Use only q, then the first two or all five local coefficients as needed."""
    g = molecule(name)
    h = model.encoder(g)
    charges = model.charges(g, h)
    if abs(float(charges.sum())) > 1e-10 or abs(float(charges[1] - charges[2])) > 1e-12:
        raise ValueError("Lost charge conservation or H equivalence")
    coeff = h.new_zeros((3, 5))
    if rank:
        indices = axes_for(g)
        if indices[:, 0].tolist() != [BISECT, ZX, ZX] or indices[1:, 1:3].tolist() != [
            [0, 2],
            [0, 1],
        ]:
            raise ValueError("Unsupported molecular frame")
        k = 2 if rank == 1 else 5
        head = model.sites[-1]
        selected = slice(1, k + 1)
        pred = linear(model.sites[:-1](h), head.weight[selected], head.bias[selected])
        coeff[:, :k] = (
            group_mean(pred, g["equivalent"], g["count"]) * model.scales.flatten()[selected]
        )
        # Center has no signed transverse axis, cancelling local mu-x and Q-xz.
        coeff[0, 0] = coeff[0, 4] = 0.0
        torch.testing.assert_close(coeff[1], coeff[2], rtol=0, atol=1e-12)
    if not (torch.isfinite(coeff).all() and torch.isfinite(charges).all()):
        raise ValueError("Invalid moments")
    return dict(q_e=charges.tolist(), coefficients=coeff.tolist())


def prm_text(prm):
    raw = bytearray()
    prm.write(raw)
    return raw.decode("ascii")


def spherical_parameters(name, terms, sites, masses):
    """One independent type per atom, using bonded polarization groups."""
    prm = mp.io.lammps.TinkerPrm(name, terms)
    offset = 1
    for row, charges, alpha, thole, cloud in sites:
        z = row["z"]
        topology = mp.Topology(len(z))
        if row["bonds"]:
            topology.add_bonds(row["bonds"])
        if topology.n_components != 1:
            raise ValueError("Disconnected spherical site group")
        for i, (element, charge, response) in enumerate(zip(z, charges, alpha, strict=True)):
            site = offset + i
            group = [offset + j for j in sorted(topology.neighbors(i))]
            prm.add_site(
                mp.io.lammps.TinkerMultipole(site, [], charge),
                element,
                masses[element],
                len(group),
                description=f"Site {site}",
                polarizability=response,
                thole=thole,
                group=group,
                vdw=None if cloud else (1.0, 0.0),
                penetration=(row["core_e"][i], row["exponent_inv_A"][i]) if cloud else None,
            )
        offset += len(z)
    return prm_text(prm)


def parameters(tables, rank, polar):
    prm = mp.io.lammps.TinkerPrm("MOLNEX-XH2", TERMS)
    for index, (name, rows) in enumerate(tables.items()):
        sym, z, mass = SPECIES[name]
        center = 2 * index + 1
        end = center + 1
        for j, (i, elem, num, m, degree, a, b) in enumerate(
            (
                (center, sym, z, mass, 2, -end, -end),
                (end, "H", 1, 1.008, 1, center, end),
            )
        ):
            mx, mz, axial, delta, xz = rows["coefficients"][j]
            theta = [
                [delta - axial / 3, 0.0, xz],
                [0.0, -delta - axial / 3, 0.0],
                [xz, 0.0, 2 * axial / 3],
            ]
            moment = mp.io.lammps.TinkerMultipole(
                i, [a, b] if rank else [], rows["q_e"][j], [mx, 0.0, mz], theta
            )
            prm.add_site(
                moment,
                num,
                m,
                degree,
                description=f"Bent {elem}",
                polarizability=RESPONSE["alpha_A3"][elem] if polar else 0.0,
                thole=RESPONSE["thole"] if polar else 0.0,
                group=[abs(a)],
                vdw=(1.0, 0.0),
            )
    return prm_text(prm)


def coordinates(entries, tables, advanced):
    lookup = {name: 2 * i + 1 for i, name in enumerate(tables)}
    parts = []
    for entry in entries:
        name = entry["species"]
        idx = lookup[name]
        parts.append(
            (
                [idx, idx + 1, idx + 1],
                [SPECIES[name][2], 1.008, 1.008],
                tables[name]["q_e"],
                [(0, 1), (0, 2)],
            )
        )
    xyz = np.concatenate([r["xyz_A"] for r in entries])
    return frames.cluster(parts, xyz, amoeba=advanced, padding=18.0)


def program(advanced, polar):
    style = "amoeba" if advanced else "full"
    declaration = POLAR_HEADER if advanced else ""
    read = ' fix kind NULL "Tinker Types"' if advanced else ""
    pair = Q_ONLY
    extra = ""
    fields = ""
    if advanced:
        flags = "mpole/rspace" + (" polar/rspace" if polar else "")
        pair = (
            f"pair_style amoeba include {flags} bond dihedral\n"
            "pair_coeff * * system.prm system.key\n"
            "special_bonds lj/coul 0.5 0.5 0.5 one/five yes\n"
        )
        extra = "compute parts all pair amoeba\n"
        fields = " c_parts[4] c_parts[5]"
    return f"""units real
boundary f f f
atom_style {style}
bond_style zero
dihedral_style none
{declaration}read_data system.data{read}
bond_coeff *
{pair}neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
{extra}thermo 1
thermo_style custom step pe ecoul evdwl emol ke etotal{fields}
thermo_modify norm no lost error format float %.17g
timestep 0.1
fix advance all nve
dump checks all custom 1 frames.dump id x y z fx fy fz
dump_modify checks sort id format float %.17g
run 5
"""


def export(request, checkpoint, dest):
    rank, polar, names = validate(request)
    model, tag = load_model(checkpoint)
    if tag != "b5":
        raise ValueError("Use a physical B5 parent without effective charges")
    tables = {name: moment_rows(model, name, rank) for name in names}
    return emit(request, tables, dest, network=sha(checkpoint))


def emit(request, tables, dest, *, network):
    """Write a checked bent cluster from its offline physical table."""
    rank, polar, names = validate(request)
    if list(tables) != names:
        raise ValueError("Mismatched bent cluster tables")
    advanced = bool(rank or polar)
    files = {
        "system.data": coordinates(request["components"], tables, advanced),
        "system.in": program(advanced, polar),
    }
    if advanced:
        files["system.prm"] = parameters(tables, rank, polar)
        files["system.key"] = "cutoff 14\ntaper 12\n"
        if polar:
            files["system.key"] += "polarization MUTUAL\npolar-iter 250\npolar-eps 1.0e-10\n"
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / "output"
        folder.mkdir()
        for k, v in files.items():
            (folder / k).write_text(v)
        save_json(request, folder / "request.json")
        save_json(tables, folder / "permanent.json")
        report = dict(
            scope="Electrostatic component only. No bonded or van der Waals interactions.",
            version="22 Jul 2025 Update 4",
            profile=PROFILE,
            conventions="q in e, coefficients (mu_x, mu_z, axial, biaxial, xz) in e A and e A^2",
            rank=rank,
            polarization=polar,
            penetration=False,
            inherited_response=request["response"],
            network=network,
            inferences=len(names),
            engine_files=sorted(files),
            files={p.name: sha(p) for p in sorted(folder.iterdir())},
        )
        save_json(report, folder / "manifest.json")
        os.replace(folder, dest)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("request", "checkpoint", "destination"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    print(export(read_json(args.request), args.checkpoint, args.destination))
