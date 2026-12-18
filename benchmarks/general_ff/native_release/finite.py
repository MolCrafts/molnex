"""Compile finite rigid clusters to standard text. No molecular dynamics code."""

from __future__ import annotations

from itertools import combinations

import molpy as mp
import numpy as np

from native_tables.periodic import pair
from native_tables.schema import check_molecule, integer
from nonbonded.identity import digest, save
from nonbonded.induction import ELECTRIC
from nonbonded.pair_export import (
    CUT,
    FAR,
    INNER,
    NATIVE,
    REAL,
    TAPER,
    emit_curve,
    fields,
    geometry,
    intra_energy,
    program,
)

GAS_TAPER = 14.0
GAS_CUT = 17.0
GAS_WINDOWS = {"gas14": (GAS_TAPER, GAS_CUT), "gas16": (16.0, 19.0), "gas22": (22.0, 24.0)}


def gas_window(req):
    """A finite single point may extend the untapered range without changing the MD default."""
    if "profile" not in req:
        return None
    profile = req["profile"]
    if not isinstance(profile, str) or profile not in GAS_WINDOWS:
        raise ValueError("Unsupported gas profile")
    return GAS_WINDOWS[profile]


def distance_limit(req):
    window = gas_window(req)
    return window[0] if window else CUT


def check_distances(x, limit=CUT):
    if not np.isfinite(x).all() or np.any(np.ptp(x, axis=0) >= limit):
        raise ValueError("Finite cluster exceeds the supported cutoff")
    box = mp.Box(mp.core.Cell.undefined())
    # Keep the working set bounded for clusters with many copies.
    for start in range(0, len(x), 128):
        stop = min(start + 128, len(x))
        d = box.pairwise_distances(x[start:stop], x[:stop])
        pairs = d[np.tril_indices(stop - start, start - 1, stop)]
        if len(pairs) and (pairs.min() <= INNER or pairs.max() >= limit):
            raise ValueError("Initial pair distance outside the finite range")


def decode(req, *, dinitrogen=False):
    gas = gas_window(req)
    keys = {"mode", "molecules", "steps"}
    if gas:
        keys.add("profile")
    if (
        set(req) != keys
        or (gas and req["steps"] != 0)
        or req["mode"] not in ("static", "mutual")
        or not integer(req["steps"], 0)
        or req["steps"] > 4096
    ):
        raise ValueError("Unrecognized finite mode or step count")
    mol = req["molecules"]
    if not isinstance(mol, list) or len(mol) < 2:
        raise ValueError("Need at least two molecules")
    entries = {}
    for i, group in enumerate(mol):
        if not isinstance(group, dict) or set(group) != {"smiles", "xyz"}:
            raise ValueError("Need explicit mapped SMILES and coordinates")
        smiles = group["smiles"]
        key = ("left", "right")[i] if len(mol) == 2 else f"m{i + 1:05d}"
        entries[key] = (
            smiles,
            check_molecule(
                smiles, [group["xyz"]], single_point=req["steps"] == 0, dinitrogen=dinitrogen
            ),
        )
    check_distances(np.concatenate([a[0] for _, a in entries.values()]), distance_limit(req))
    return entries


def write_curves(dest, tables, on, *, taper=TAPER, cut=CUT):
    sites = [(name, t, i) for name, t in tables.items() for i in range(len(t["q"]))]
    coeff = []
    known = {}
    with (dest / "system.table").open("w") as f:
        f.write(
            "# UNITS: real  CONTRIBUTOR: MolNex  COMMENT: dimer penetration and vdW\n"
            if len(tables) == 2
            else "# UNITS: real  COMMENT: cluster penetration and vdW\n"
        )
        for (i, (left, a, u)), (j, (right, b, v)) in combinations(enumerate(sites, 1), 2):
            if left == right:
                continue
            x = pair((a, u), (b, v))
            y = pair((b, v), (a, u))
            key = tuple(x) + tuple(y)
            if key not in known:
                tag = f"C{len(known)}"
                count = emit_curve(f, tag, x, y, ELECTRIC if on else REAL, taper=taper, cut=cut)
                known[key] = (tag, count)
            coeff.append(f"pair_coeff {i} {j} table system.table {known[key][0]}")
    return coeff, known


def export(dest, req, items, tables, info):
    dest.mkdir()
    names = tuple(items)
    on = info["polarization"]
    if tuple(tables) != names or any(("alpha" in t) != on for t in tables.values()):
        raise ValueError("Ordering or polarization changed")
    x = np.concatenate([a[0] for _, a in items.values()])
    gas = gas_window(req)
    if gas:
        if type(req["steps"]) is not int or req["steps"] != 0:
            raise ValueError("Gas profiles require a single point")
        check_distances(x, gas[0])
    taper, cut = gas or (TAPER, CUT)
    far = cut if gas else FAR
    coeff, curves = write_curves(dest, tables, on, taper=taper, cut=cut)
    data = geometry(tables, x, on, names=names)
    if len(names) > 2:
        data = data.replace("Rigid dimer", "Rigid cluster")
    (dest / "system.data").write_text(data)
    (dest / "system.in").write_text(program(coeff, on, req["steps"], far=far))
    files = ["system.in", "system.data", "system.table"]
    offset = 0.0
    if on:
        files.extend(["system.prm", "system.key"])
        text = fields(tables, names=names)
        (dest / "system.prm").write_text(
            text if len(names) == 2 else text.replace("MOLNEX-DIMER", "MOLNEX-CLUSTER")
        )
        (dest / "system.key").write_text(
            f"cutoff {far:g}\ntaper {taper if gas else CUT:g}\n"
            "polarization MUTUAL\npolar-iter 250\npolar-eps 1e-10\n"
        )
        offset = sum(intra_energy(tables[k], items[k][1][0]) for k in names)
    params = save(
        dest / "parameters.json",
        dict(
            frozen=info["signed"],
            input=info["freeze"],
            molecules=tables,
            initial=x.tolist(),
            polarization=on,
            permanent_rank=0,
            units=["angstrom", "e", "kcal/mol"],
            bare_internal=offset,
            **({"profile": req["profile"]} if gas else {}),
        ),
    )
    save(
        dest / "deck.json",
        dict(
            files={k: digest(dest / k) for k in files},
            parameters=params,
            network_calls_per_step=0,
            steps=req["steps"],
            curves=len(curves),
            pairs=len(coeff),
            minimum=INNER,
            taper=taper,
            cut=cut,
            native_grid=NATIVE,
        ),
    )
