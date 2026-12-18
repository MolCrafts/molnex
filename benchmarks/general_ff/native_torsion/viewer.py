"""Build a local inspector from the sealed 22 native trajectories and the 1–4 contrasts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import molpy as mp
import numpy as np

from nonbonded.identity import digest, read

ARCHIVE = "14c8b6c402ca418370d15db8162b7becf1432467a537b20ed0f77b70fabbad45"
MANIFEST = "ceae96a501b673fd6152733a65233608cdc200c7ea7b5fbae3c53e95c6057060"
RESULTS = "9f649ccd1f5c2cb5e011e87c2fcd817e134b6082c500523363bed50f642bb665"
SINGLE = "a4951687b77d81fd026bb144acdbcdef8b297d48abc08828e12720fc47bb98b7"
HERE = Path(__file__).resolve().parent


def measured(x, coeff):
    ids = coeff[:, :4].astype(int)
    phi = mp.Box(mp.core.Cell.undefined()).dihedral_angles(np.asarray(x, dtype=float), ids)
    k, sign, n = coeff[:, 4:].T
    return np.rad2deg(phi), (k * (1 + sign * np.cos(n * phi))).sum(-1)


def read_case(folder, receipt, proof):
    doc = read(folder / "report.json", receipt["report"])
    h = read(folder / "inference.json", receipt["inputs"]["inference.json"])
    d = read(folder / "deck.json", h["deck"])
    p = read(folder / "parameters.json", d["parameters"])
    if (
        not proof["passed"]
        or not receipt["quick"]
        or proof["errors"] != doc["errors"]
        or digest(folder / "reference.log") != doc["log"]
        or digest(folder / "reference.dump") != doc["dump"]
        or h["graphs"] != 2
        or h["copies"] != 4
        or d["network_calls_per_step"]
        or h["graph_calls_per_step"]
    ):
        raise ValueError("Unverified native case")
    atoms = []
    bonds = []
    coeff = []
    for obj in p["instances"]:
        t = p["templates"][obj["name"]]
        j = obj["start_id"] - 1
        atoms.extend([[obj["molecule"], z, q] for z, q in zip(t["z"], t["q"], strict=True)])
        bonds.extend([[j + a, j + b] for a, b in t["bonds"]])
        coeff.extend(
            [
                [*(i - 1 + j for i in row[:4]), *row[4:]]
                for row in p["harmonic"][obj["name"]]["dihedrals"]
            ]
        )
    thermo = mp.io.read_lammps_log(folder / "reference.log").runs[0].thermo
    if thermo.columns[-3:] != ["E_bond", "E_angle", "E_dihed"] or thermo.rows.shape != (9, 12):
        raise ValueError("Wrong thermodynamic columns")
    np.testing.assert_array_equal(thermo.rows, proof["thermo"])
    x = []
    with mp.io.lammps.LammpsDumpReader(folder / "reference.dump") as frames:
        for snap, t in zip(frames, thermo.rows, strict=True):
            if snap.meta["timestep"] != t[0]:
                raise ValueError("Wrong frame time")
            by_atom = snap["atoms"]
            np.testing.assert_array_equal(by_atom["id"], np.arange(1, len(atoms) + 1))
            np.testing.assert_array_equal(by_atom["mol_id"], np.asarray(atoms)[:, 0])
            x.append(
                np.column_stack([by_atom[k] for k in ("xu", "yu", "zu", "fx", "fy", "fz")])
            )
    x = np.stack(x)
    angles, energy = measured(x[:, :, :3], np.array(coeff))
    delta = (angles - np.array(proof["dihedrals"]) + 180) % 360 - 180
    np.testing.assert_allclose(delta, 0.0, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(energy, thermo.rows[:, 11], atol=1e-10, rtol=0.0)
    relative = (angles - angles[0] + 180) % 360 - 180
    np.testing.assert_allclose(
        np.abs(relative).max(), proof["proper_change_deg"], atol=1e-10, rtol=0.0
    )
    return dict(
        atoms=atoms,
        bonds=bonds,
        proper=coeff,
        phi=angles.tolist(),
        relative=relative.tolist(),
        x=x.tolist(),
        thermo=thermo.rows.tolist(),
        dt=d["timestep_fs"],
        errors=proof["errors"],
        graphs=h["graphs"],
        retained=h["retained_r1_parameters"],
        total=h["full_r1_parameters"],
    )


def build(kit, out):
    if digest(kit / "SHA256SUMS") != MANIFEST:
        raise ValueError("Unexpected source archive")
    for line in (kit / "SHA256SUMS").read_text().splitlines():
        sha, leaf = line.split("  ", 1)
        if digest(kit / leaf) != sha:
            raise ValueError("Different archive member")
    md = read(kit / "evidence/trajectories.json", RESULTS)
    qp = read(kit / "evidence/points.json", SINGLE)
    index = read(kit / "index.json")
    if index["results"] != RESULTS or md["permit"] != SINGLE or not len(index["cases"]) == 22:
        raise ValueError("Missing evidence")
    cases = {
        k: read_case(kit / "native" / k, v, md["cases"][v["label"]])
        for k, v in index["cases"].items()
    }
    scales = {
        k.split("-")[0]: v["scale14"]
        for k, v in qp["symmetry"].items()
        if k.endswith("-P2-strict") and v["passed"]
    }
    if len(scales) != 4 or not all(scales.values()):
        raise ValueError("Incomplete scaling study")
    payload = json.dumps(
        dict(cases=cases, scales=scales),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    content = (HERE / "viewer.html.in").read_text().replace("@@DATA@@", payload)
    content = content.replace("@@SCRIPT@@", (HERE / "viewer.js").read_text()).replace(
        "@@SHA@@", ARCHIVE
    )
    out.write_text(content)
    print(len(cases), out.stat().st_size, digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("out", type=Path)
    build(**vars(p.parse_args()))
