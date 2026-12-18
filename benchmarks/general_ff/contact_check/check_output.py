"""Read a LAMMPS single point and check it against an archived example. Stdlib only."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def atoms(path):
    raw = (path / "frames.dump").read_text().splitlines()
    if (
        raw[:3] != ["ITEM: TIMESTEP", "0", "ITEM: NUMBER OF ATOMS"]
        or raw[8] != "ITEM: ATOMS id x y z fx fy fz"
        or len(raw) != 9 + int(raw[3])
    ):
        raise ValueError("Expected one unmodified zero-step atom dump")
    rows = {}
    for line in raw[9:]:
        identifier, *rest = line.split()
        values = [float(v) for v in rest]
        if len(values) != 6 or not all(map(math.isfinite, values)):
            raise ValueError("Invalid columns")
        rows[int(identifier)] = values
    if set(rows) != set(range(1, 1 + int(raw[3]))):
        raise ValueError("Missing or duplicate atoms")
    return rows


def energy(path, polar):
    raw = (path / "log.lammps").read_text().splitlines()
    keys = ["Step", "PotEng", "E_coul", "E_vdwl", "E_mol", "KinEng", "TotEng"]
    if polar:
        keys.extend(["c_parts[4]", "c_parts[5]"])
    header = [i for i, line in enumerate(raw) if line.split() == keys]
    if len(header) != 1 or any(("WARNING:" in s or "ERROR:" in s) for s in raw):
        raise ValueError("Check engine log and warnings")
    values = [float(v) for v in raw[header[0] + 1].split()]
    if (
        len(values) != len(keys)
        or not all(map(math.isfinite, values))
        or values[0] != 0
        or values[5] != 0
        or not any("for 0 steps with" in s for s in raw)
    ):
        raise ValueError("Expected unintegrated configuration")
    pol = values[8] if polar else 0.0
    return values[1], [values[2] - pol, pol, values[3]]


def check(root, trial=None):
    ref = root / "recorded"
    target = json.loads((ref / "audit.json").read_text())
    params = json.loads((root / "parameters.json").read_text())
    new = trial or root
    e, parts = energy(new, params["polarization"])
    current, expected = atoms(new), atoms(ref)
    if set(current) != set(expected) or target["offset"] != params["bare_internal"]:
        raise ValueError("Wrong reference case")
    interaction = e - params["bare_internal"]

    def error(columns):
        return max(abs(current[i][j] - expected[i][j]) for i in current for j in columns)

    check_xyz = error(range(3))
    check_f = error(range(3, 6))
    check_e = abs(interaction - target["engine"])
    check_terms = max(abs(v - w) for v, w in zip(parts, target["engine_components"], strict=True))
    if check_xyz > 1.0e-10 or max(check_e, check_f, check_terms) > 1e-5:
        raise ValueError(("Mismatch", check_xyz, check_e, check_terms, check_f))
    return dict(
        case=root.name,
        interaction_kcal_mol=interaction,
        reference_kcal_mol=target["target"],
        difference_kcal_mol=interaction - target["target"],
        replay_energy=check_e,
        replay_force=check_f,
        replay_parts=check_terms,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--trial", type=Path)
    a = parser.parse_args()
    print(json.dumps(check(a.case.resolve(), a.trial), indent=2, allow_nan=False))
