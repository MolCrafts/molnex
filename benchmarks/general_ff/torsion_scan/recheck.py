"""Independent standard-library reader for the distributed native torsion curves."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


def length(v):
    return math.sqrt(dot(v, v))


def diff(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def torque(info, x, f):
    _, j, k, _ = (i - 1 for i in info["path"])
    axis = diff(x[k], x[j])
    return sum(dot(cross(diff(x[i], x[j]), f[i]), axis) for i in info["moving"]) / length(axis)


def checked(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def measured(base, name, mode, systems, lookup):
    case = base / "native" / (name + "-" + mode)
    reference = base / "reference" / case.name
    doc = read(case / "case.json")
    for k, v in doc["files"].items():
        checked(hashlib.sha256((case / k).read_bytes()).hexdigest() == v, "Wrong deck")
    log = (reference / "log.lammps").read_text()
    rows = [r.split() for r in log.splitlines() if len(r.split()) == 12 and r.split()[0].isdigit()]
    checked(
        len(rows) == doc["frames"] == 26 * len(doc["scans"])
        and "WARNING:" not in log
        and "ERROR:" not in log,
        "Missing native output or warning",
    )
    lines = iter((reference / "frames.dump").read_text().splitlines())
    maximum = 0.0
    for i, r in enumerate(rows):
        key = doc["scans"][i // 26]
        info = systems[key]
        n = len(info["molecule"]["z"])
        checked(
            next(lines) == "ITEM: TIMESTEP"
            and int(next(lines)) == i == int(r[0])
            and next(lines) == "ITEM: NUMBER OF ATOMS"
            and int(next(lines)) == 2 * n,
            "Wrong step or size",
        )
        for _ in range(4):
            next(lines)
        checked(next(lines) == "ITEM: ATOMS id mol type q xu yu zu fx fy fz", "Wrong columns")
        atoms = [[float(t) for t in next(lines).split()] for _ in range(2 * n)]
        for j, z in enumerate(atoms):
            checked(
                z[0] == j + 1 and z[1] == 1 + j // n and all(map(math.isfinite, z)),
                "Wrong atom or nonfinite data",
            )
        x = [row[4:7] for row in atoms]
        f = [row[7:10] for row in atoms]
        for j in range(n):
            p = info["xyz"][i % 26][j]
            for a, offset in ((j, 7.0), (j + n, 21.0)):
                checked(length(diff(diff(x[a], p), [offset] * 3)) < 1e-10, "Wrong coordinates")
            checked(length(diff(f[j], f[j + n])) < 1e-8, "Inconsistent copies")
        if i % 26 < 24:
            row = lookup[key, mode, i % 26]
            raw = torque(info, x, f)
            delta = max(
                abs(float(r[1]) / 2 - float(row["energy_kcal_mol"])),
                abs(raw - float(row["torque_kcal_mol_rad"])),
            )
            maximum = max(maximum, delta)
            checked(delta < 1e-8, "Changed native energy or torque")
    checked(next(lines, None) is None, "Extra coordinates")
    return maximum, len(rows)


def main(base):
    for line in (base / "SHA256SUMS").read_text().splitlines():
        sha, k = line.split("  ", 1)
        checked(hashlib.sha256((base / k).read_bytes()).hexdigest() == sha, "Hash mismatch " + k)
    systems = read(base / "evidence/geometry.json")["systems"]
    h = read(base / "evidence/scores.json")
    with (base / "curves.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    lookup = {(r["scan"], r["method"], int(r["degree"]) // 15): r for r in rows}
    checked(len(lookup) == len(rows) == 5 * 12 * 24, "Incomplete curves")
    stats = []
    for method in h["macro"]:
        em, tm = [], []
        for key in systems:
            qm = [lookup[key, "qm", j] for j in range(24)]
            other = [lookup[key, method, j] for j in range(24)]
            de = [
                float(a["energy_kcal_mol"]) - float(b["energy_kcal_mol"])
                for a, b in zip(other, qm, strict=True)
            ]
            dt = [
                float(a["torque_kcal_mol_rad"]) - float(b["torque_kcal_mol_rad"])
                for a, b in zip(other, qm, strict=True)
            ]
            offset = fmean(de)
            em.append(fmean(abs(v - offset) for v in de))
            tm.append(fmean(map(abs, dt)))
        checked(
            abs(fmean(em) - h["macro"][method]["energy_mae"]) < 1e-8
            and abs(fmean(tm) - h["macro"][method]["torque_mae"]) < 1e-8,
            "Changed score",
        )
        stats.append((method, fmean(em), fmean(tm)))
    comparisons = [
        measured(base, name, mode, systems, lookup)
        for name in ("ethanol", "ethane", "methanol", "dme")
        for mode in ("P2", "S2", "P1", "S1", "P0", "off14")
    ]
    checked(sum(n for _, n in comparisons) == 780, "Missing native frames")
    print("780 native frames. Maximum tabulation error", max(a for a, _ in comparisons))
    print("Method      Energy MAE    Torque MAE")
    for m, e, t in stats:
        print(f"{m:10} {e:11.6f} {t:13.6f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    main(p.parse_args().base)
