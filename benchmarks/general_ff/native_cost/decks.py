"""Create matched rigid water inputs for the 33 timing and small-box checks.

All files are rendered once. Only the nonbonded form and corresponding static
parameters differ between configurations. This module does not run an engine.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from chemistry import features, mapped_mol
from medium.shards import load
from medium.static_tables import charge_checks
from multiframe.latent import MODELS
from native_tables.periodic import FILES, frame
from nonbonded.identity import digest, read, save
from nonbonded.sealed import EXTERNAL
from predict import graph

SPEC = "ccc4b2f6e819f573d6f2fd88a5aeca40c216df5b81162989abd47a47342c9892"
WATER = "4a32a023b16d784984ec7b040f608fb64c283213eb36616b0ed5eddb0b132b50"
META = "9580120c546666f756e3952426b073348f717bba4c0e18a51a09d8d7be8fc91c"
UID = "u4abf4e449476aca823fac4b8"
CASES = ("effective", "lj", "spline", "lj_lookup", "effective_lookup")
TRAJECTORY = ("lj", "spline", "lj_lookup")
PROFILES = {
    "check": (4, 32.0, 48, 16, 0.1),
    "fixed": (729, 27.936, 36, 128, 1.0e-6),
    "nve": (729, 27.936, 36, 128, 0.1),
}


@torch.inference_mode()
def parameters(root, production, base):
    h = read(base / "records/catalog-official.meta.json", META)
    raw = read(base / "records/catalog-official.json", EXTERNAL)[UID]["ff"]
    g = read(base / "records/catalog.json", h["catalog"])[UID]
    p = read(root / "deck.json", WATER)
    desc = read(root / "parameters.json", p["parameters"])
    main = desc["templates"]["water"]
    if (
        h["records"] != EXTERNAL
        or any(g[k] != main[k] for k in ("smiles", "z", "net", "bonds"))
        or g["z"] != [8, 1, 1]
        or g["net"] != 0
        or p["molecules"] != 729
        or p["atoms"] != 2187
        or p["files"] != {k: digest(root / k) for k in FILES}
    ):
        raise ValueError("Different source water")
    model, info = load(production / "shards/b8m", (1, 8), "effective", expected_hash=MODELS["r1"])
    f = graph(g["z"], features(mapped_mol(g["smiles"])))
    q = model(f, reference=True)["effective"]
    charge_checks(q, dict(g, uid=UID), f)
    ff = raw["params"]
    qo = ff["q"][0]
    applied = [qo, -0.5 * qo, -0.5 * qo]
    change = float(np.max(np.abs(np.asarray(applied) - ff["q"])))
    if (
        change > 1.0e-7
        or min(ff["sigma"] + ff["epsilon"]) <= 0
        or any(ff[k][1] != ff[k][2] for k in ("sigma", "epsilon"))
    ):
        raise ValueError("Invalid static O/H mapping")
    fields = dict(effective=dict(g, q=q.tolist()), lj=dict(g, **ff) | dict(q=applied), spline=main)
    manifest = dict(
        r1=MODELS["r1"],
        selected=info["retained"],
        original=WATER,
        official=EXTERNAL,
        provenance=META,
        maximum_adjustment=change,
        oxygen_preserved=qo,
        original_drift=raw["drift"],
    )
    return fields, manifest


def setup(name, t, mesh, steps, dt, original):
    tag = name.removesuffix("_lookup")
    if tag == "spline":
        script = original.split("kspace_modify")[0]
    else:
        kind = "coul/long" if tag == "effective" else "lj/cut/coul/long"
        coeff = ["pair_coeff * *"]
        options = "" if name.endswith("_lookup") else " table 0"
        if tag == "lj":
            coeff = [
                f"pair_coeff {i + 1} {i + 1} {t['epsilon'][i]:.17g} {t['sigma'][i]:.17g}"
                for i in range(2)
            ]
            options += " mix arithmetic shift yes"
        extra = ("pair_modify" + options + "\n") if options else ""
        script = f"""units real
atom_style full
boundary p p p
bond_style zero
special_bonds lj/coul 0.0 0.0 0.0
read_data system.data
bond_coeff *
pair_style {kind} 12.0
{chr(10).join(coeff)}
{extra}kspace_style pppm 1e-07
"""
    script += f"""kspace_modify gewald 0.36 order 7 mesh {mesh} {mesh} {mesh}
neighbor 0.55 bin
neigh_modify delay 0 every 1 check yes
timestep {dt}
fix bodies all rigid/nve molecule
thermo {steps // 2}
thermo_style custom step pe ecoul elong evdwl emol ke etotal
thermo_modify norm no lost error format float %.17g
dump audit all custom {steps // 2} frames.dump id mol type q xu yu zu fx fy fz
dump_modify audit sort id format float %.17g
run {steps}
"""
    return script


def inputs(root, study, production, base):
    if digest(root / "evidence/acceptance.md") != SPEC:
        raise ValueError("Unverified cost protocol")
    src = study / "accurate/water"
    fields, manifest = parameters(src, production, base)
    old = mp.io.read_lammps_data((src / "system.data").read_bytes(), atom_style="full")
    x = np.column_stack([old["atoms"][k] for k in "xyz"]).reshape(729, 3, 3)
    np.save(root / "records/coordinates.npy", x, allow_pickle=False)
    index = {}
    for trial, (n, box, mesh, steps, dt) in PROFILES.items():
        index[trial] = {}
        for name in TRAJECTORY if trial == "nve" else CASES:
            dst = root / "decks" / trial / name
            dst.mkdir(parents=True, exist_ok=True)
            tag = name.removesuffix("_lookup")
            t = dict(fields[tag], type_id=[1, 2, 2])
            templates = {"water": t}
            items = {"water": (None, x[:n])}
            instances, count = frame(items, templates, {"water": t["type_id"]}, box, dst)
            if count != 3 * n:
                raise ValueError("Incorrect box size")
            p = dict(box_A=box, templates=templates, instances=instances)
            script = setup(name, t, mesh, steps, dt, (src / "system.in").read_text())
            (dst / "system.in").write_text(script)
            files = ["system.data", "system.in"]
            if tag == "spline":
                files.append("system.table")
                shutil.copyfile(src / "system.table", dst / "system.table")
                if n == 729 and digest(src / "system.data") != digest(dst / "system.data"):
                    raise ValueError("Original static system changed")
            record = dict(
                files={k: digest(dst / k) for k in files},
                name=name,
                trial=trial,
                dt=dt,
                atoms=count,
                molecules=n,
                steps=steps,
                save_every=steps // 2,
                mesh=mesh,
                params=save(dst / "parameters.json", p),
            )
            index[trial][name] = save(dst / "deck.json", record)
    result = dict(
        index=index,
        source=digest(Path(__file__)),
        protocol=SPEC,
        coords=digest(root / "records/coordinates.npy"),
        **manifest,
    )
    print(manifest)
    print(save(root / "records/decks.json", result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "study", "production", "base"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    inputs(**vars(p.parse_args()))
