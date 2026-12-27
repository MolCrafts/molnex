"""Generate ordinary text for LAMMPS. This module neither advances time nor evaluates MD."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from native_moments import INTERMOLECULAR, POLAR_HEADER, prm_text

from native_rank import frames, selection
from native_release import finite
from native_tables import inference
from native_tables.export import request
from nonbonded.identity import digest, save
from nonbonded.pair_export import CUT, FAR, INNER, MASS, NATIVE, TAPER, geometry


def parameters(tables, *, name="MOLNEX-RIGID"):
    prm = mp.io.lammps.TinkerPrm(name, INTERMOLECULAR)
    offset = 1
    for t in tables.values():
        adj = frames.neighbors(t)
        ids = list(range(offset, offset + len(adj)))
        if "tinker" in t and list(t["tinker"]) != ids:
            raise ValueError("Inconsistent Tinker type order")
        for i, (z, charge, f) in enumerate(zip(t["z"], t["q"], t["frames"], strict=True)):
            k = offset + i
            moment = frames.multipole(k, offset, charge, f)
            if not all(offset <= abs(j) < offset + len(adj) for j in moment.axes):
                raise ValueError("Axis crosses a template boundary")
            prm.add_site(
                moment,
                int(z),
                MASS[z] if z in MASS else mp.Element.by_number(int(z)).mass,
                len(adj[i]),
                description=f"Site {k}",
                polarizability=t["alpha"][i] if "alpha" in t else 0.0,
                thole=t.get("thole", 0.0),
                group=[offset + j for j in sorted(adj[i])],
                vdw=(1.0, 0.0),
            )
        offset += len(adj)
    return prm_text(prm)


def radial(tables):
    # The common curve writer accepts (q, core, k, A, B, C, D). For a pure
    # penetration table both amplitudes are exactly zero. No fitted dispersion
    # or repulsion parameters are read or stored when the head is switched off.
    def row(t):
        if "abcd" in t:
            return t
        n = len(t["z"])
        return dict(
            t, category=[0] * n, blocks=[0], abcd=[[[0.0, 1.0, 0.0, 1.0]] for _ in range(n)]
        )

    return {k: row(t) for k, t in tables.items()}


def use_amoeba(cfg):
    return cfg["permanent_rank"] > 0 or cfg["polarization"]


def program(req, coeff):
    on = use_amoeba(req)
    far = finite.gas_window(req)[1] if selection.profile(req) else FAR
    polar = req["polarization"]
    style = "amoeba" if on else "full"
    extra = POLAR_HEADER if on else ""
    arg = ' fix kind NULL "Tinker Types"' if on else ""
    base = (
        "amoeba include mpole/rspace" + (" polar/rspace" if polar else "") + " bond dihedral"
        if on
        else f"coul/cut {far}"
    )
    values = " system.prm system.key" if on else ""
    if coeff:
        style_line = f"hybrid/overlay {base} table spline {NATIVE}"
        pair_line = "pair_coeff * * " + ("amoeba" if on else "coul/cut") + values
    else:
        style_line = base
        pair_line = "pair_coeff * *" + values
    assignments = "\n".join([pair_line, *coeff])
    special = "lj/coul 0.5 0.5 0.5 one/five yes" if on else "lj/coul 0 0 0"
    exclusion = "" if on else " exclude molecule/intra all"
    compute = "compute parts all pair amoeba\n" if on else ""
    details = " c_parts[4] c_parts[5]" if on else ""
    steps = req["steps"]
    if steps and req["short_range"] not in selection.READOUTS:
        raise ValueError("Cannot integrate pure electrostatics")
    integrator = "bodies all rigid/nve molecule" if steps else "evaluate all nve"
    return f"""units real
boundary f f f
atom_style {style}
bond_style zero
dihedral_style none
{extra}read_data system.data{arg}
bond_coeff *
pair_style {style_line}
{assignments}
special_bonds {special}
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes{exclusion}
{compute}timestep 0.1
fix {integrator}
thermo 1
thermo_style custom step pe ecoul evdwl emol ke etotal{details}
thermo_modify norm no lost error format float %.17g
dump audit all custom 1 frames.dump id x y z fx fy fz
dump_modify audit sort id format float %.17g
run {steps}
""" + ("" if steps else "unfix evaluate\n")


def render(dest, req, items, model, meta):
    if selection.flags(req) != meta["settings"]:
        raise ValueError("Mismatched switches")
    dest.mkdir()
    if meta.get("site_response") is not None:
        # Optional pure-field extension. Keep installations with only the original
        # R1 shards independent of the response head and its code.
        from r1_response.generate import evaluate

        tables, graphs = evaluate(items, model, meta)
    else:
        tables, graphs = selection.evaluate(items, model, meta)
    x = np.concatenate([v[1][0] for v in items.values()])
    on = use_amoeba(req)
    mode = selection.profile(req)
    taper, cut = finite.gas_window(req) or (TAPER, CUT)
    far = cut if mode else FAR
    finite.check_distances(x, taper if mode else cut)
    files = ["system.data", "system.in"]
    if on:
        for name, row in tables.items():
            row["frames"] = frames.project(row, items[name][1][0])
        (dest / "system.prm").write_text(parameters(tables))
        (dest / "system.key").write_text(
            f"cutoff {far:g}\ntaper {taper if mode else CUT:g}\n"
            "polarization MUTUAL\npolar-iter 250\npolar-eps 1e-10\n"
        )
        files.extend(["system.prm", "system.key"])
    coeff, curves = [], {}
    if req["penetration"]:
        coeff, curves = finite.write_curves(dest, radial(tables), on, taper=taper, cut=cut)
        files.append("system.table")
    data = geometry(tables, x, on, names=tuple(tables))
    (dest / "system.data").write_text(data.replace("Rigid dimer", "Rigid cluster"))
    (dest / "system.in").write_text(program(req, coeff))
    params = save(
        dest / "parameters.json",
        dict(
            base=meta["base"],
            short_range_release=meta["short_range"],
            molecules=tables,
            initial=x.tolist(),
            **mode,
            settings=meta["settings"],
            units=["angstrom", "e", "kcal/mol"],
            dipole_unit="e angstrom",
            quadrupole_unit="e angstrom^2",
            convention="Buckingham",
        ),
    )
    deck = save(
        dest / "deck.json",
        dict(
            files={k: digest(dest / k) for k in files},
            parameters=params,
            steps=req["steps"],
            network_calls_per_step=0,
            pairs=len(coeff),
            curves=len(curves),
            minimum=INNER,
            taper=taper if coeff else None,
            cut=cut,
            **mode,
            native_grid=NATIVE if coeff else 0,
            amoeba=on,
        ),
    )
    report = dict(
        meta,
        **mode,
        graphs=graphs,
        copies=len(items),
        graph_calls_per_step=0,
        request=save(dest / "request.json", req),
        deck=deck,
    )
    save(dest / "inference.json", report)
    return report


def execute(root, req, destination=None, *, slice_only=False):
    cfg, items, elements = selection.decode(req)
    plan = selection.plan(root, cfg, elements)
    if destination is None:
        return plan
    dest = Path(destination)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        target = Path(temp) / "selected"
        if slice_only:
            inference.copy_selection(root, target, plan)
        else:
            plan = render(target, req, items, selection.load(root, plan), plan)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        target.rename(dest)
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--plan", action="store_true")
    out.add_argument("--slice", type=Path)
    out.add_argument("--out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    plan = execute(
        a.weights, request(a.request), a.out or a.slice, slice_only=a.slice is not None
    )
    print(json.dumps(plan, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
