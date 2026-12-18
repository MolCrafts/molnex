"""Embed the measured positions, charges, forces and thermodynamic records."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import molpy as mp
import numpy as np

from nonbonded.identity import digest, read

ARCHIVE = "4eb9c3280155844e51acf2b7eac2a148a076a68eab2abc88f4f6abe7c78d3e67"
MANIFEST = "8e965bdbfc07fef2b40a15a23e12f42944959eaa10ae1878b475fb5075a5f4db"
RESULTS = "df146126e860ca24468536f3916b2fc5a7c3f5d67143ed16b801e481e96f5547"
HERE = Path(__file__).resolve().parent
TERMS = [
    "Step",
    "PotEng",
    "E_coul",
    "E_vdwl",
    "E_mol",
    "KinEng",
    "TotEng",
    "c_parts[4]",
    "c_parts[5]",
    "E_bond",
    "E_angle",
]


def load(base):
    path = base / "SHA256SUMS"
    if digest(path) != MANIFEST:
        raise ValueError("Unrecognized bundle")
    for line in path.read_text().splitlines():
        h, k = line.split("  ", 1)
        if digest(base / k) != h:
            raise ValueError("Changed bundle entry")
    book = read(base / "index.json")
    checks = read(base / "evidence/trajectories.json", RESULTS)
    if book["results"] != RESULTS or set(checks["cases"]) != {
        d["label"] for d in book["cases"].values()
    }:
        raise ValueError("Inconsistent tests")
    out = {}
    for k, r in book["cases"].items():
        folder = base / "native" / k
        h = read(folder / "inference.json", r["inputs"]["inference.json"])
        deck = read(folder / "deck.json", h["deck"])
        params = read(folder / "parameters.json", deck["parameters"])
        row = checks["cases"][r["label"]]
        proof = read(folder / "report.json", r["report"])
        if not row["passed"] or row["failed"] or row["errors"] != proof["errors"]:
            raise ValueError(k)
        start = []
        edges = []
        for inst in params["instances"]:
            table = params["templates"][inst["name"]]
            base_id = inst["start_id"] - 1
            for i, z in enumerate(table["z"]):
                start.append([inst["molecule"], z, table["q"][i]])
            edges.extend([[base_id + i, base_id + j] for i, j in table["bonds"]])
        atom = np.array(start)
        dump = folder / "reference.dump"
        log = folder / "reference.log"
        if digest(dump) != proof["dump"] or digest(log) != proof["log"]:
            raise ValueError(k)
        thermo = mp.io.read_lammps_log(log).runs[0].thermo
        if thermo.columns != TERMS or thermo.rows.shape != (9, 11):
            raise ValueError("Column order")
        frames = []
        with mp.io.lammps.LammpsDumpReader(dump) as file:
            for data, row_t in zip(file, thermo.rows, strict=True):
                atoms = data["atoms"]
                np.testing.assert_array_equal(atoms["id"], np.arange(1, 17))
                np.testing.assert_array_equal(atoms["mol_id"], atom[:, 0])
                np.testing.assert_allclose(atoms["charge"], atom[:, 2], atol=1e-13, rtol=0)
                if data.meta["timestep"] != row_t[0]:
                    raise ValueError("Frame order")
                a = np.column_stack([atoms[q] for q in ("xu", "yu", "zu", "fx", "fy", "fz")])
                frames.append(dict(x=a.tolist(), t=row_t.tolist()))
        drift = np.max(abs(thermo.rows[:, 6] - thermo.rows[0, 6])) / 4
        if abs(drift - row["errors"]["drift"]) > 1e-12:
            raise ValueError("Drift summary")
        out[k] = dict(
            atoms=start,
            bonds=edges,
            frames=frames,
            dt=deck["timestep_fs"],
            errors=row["errors"],
            graphs=h["graphs"],
            kept=h["retained_r1_parameters"],
            total=h["full_r1_parameters"],
            angle=row["angle_change_deg"],
            stretch=row["bond_change_A"],
            label=r["label"],
        )
    if len(out) != 14:
        raise ValueError("Incomplete tests")
    return out


def build(src, out):
    cases = load(src)
    template = (HERE / "viewer.html.in").read_text()
    data = json.dumps(cases, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    page = (
        template.replace("@@SHA@@", html.escape(ARCHIVE))
        .replace("@@JS@@", (HERE / "viewer.js").read_text())
        .replace("@@DATA@@", data)
    )
    out.write_text(page)
    print(len(cases), len(page), digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.src, a.out)
