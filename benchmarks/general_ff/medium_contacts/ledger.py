"""Pure validation for split-specific label files and restart checkpoints."""

from __future__ import annotations

from collections import Counter

import numpy as np

from rigid_force.references import digest, read, validate

DESIGN = "3a6f82bb9fca49a5bc1118465d5c9bd9156568ec3d4c6db2b7ef86ee561888d4"
GEOMETRY = "476db6eead833b68451462a71e418c1090f52a91ed22cd2b1169181de2e9a3fe"
CAPACITY = 31 * 2**30
PARTITIONS = {"dev": 320, "fit": 2560, "confirm": 384}
LIMITS = dict(net=0.002, energy=0.001, force=0.005)


def ids(doc, part, pairs):
    if (
        part not in PARTITIONS
        or type(pairs) is not int
        or pairs % 64
        or not 64 <= pairs <= PARTITIONS[part]
    ):
        raise ValueError("Invalid split or incomplete blocks")
    out = [
        i for i, p in enumerate(doc["records"]) if p["split"] == part and p["block"] < pairs // 64
    ]
    if (
        len(out) != pairs
        or len({doc["records"][i]["pair"] for i in out}) != pairs
        or any(doc["records"][i]["block"] != j // 64 for j, i in enumerate(out))
    ):
        raise ValueError("Invalid prefix")
    for start in range(0, pairs, 64):
        expected = Counter(
            {
                (c, f): n
                for c, n in (("light", 16), ("S", 4), ("P", 4), ("halogen", 8))
                for f in (True, False)
            }
        )
        seen = Counter(
            (doc["records"][i]["category"], doc["records"][i]["face"])
            for i in out[start : start + 64]
        )
        if expected != seen:
            raise ValueError("Unexpected sampling fractions")
    return out


def sources(doc, groups):
    rosters = {k: ids(doc, k, n) for k, n in groups.items()}
    if set(groups) != set(PARTITIONS):
        raise ValueError("Missing partitions")
    seen = set()
    orientations = {}
    for name, selected in rosters.items():
        keys = {doc["records"][i][k] for i in selected for k in ("left", "right")}
        if seen & keys or any(doc["monomers"][k]["split"] != name for k in keys):
            raise ValueError("Monomer leakage")
        seen |= keys
        used = {r[t] for i in selected for r in doc["records"][i]["poses"] for t in ("a", "b")}
        if {doc["orientations"][t]["id"] for t in used} != keys:
            raise ValueError("Missing density orientations")
        orientations[name] = sorted(used)
    return rosters, orientations


def isolated(doc, uid, report):
    meta = doc["monomers"][doc["orientations"][uid]["id"]]
    if (
        report["nao"] != meta["basis"]
        or not np.isfinite([report["energy"], report["seconds"]]).all()
        or not 0 < report["seconds"]
        or not 0 <= report["electron_error"] <= 1e-7
        or not 1 <= report["cycles"] <= 80
        or min(report["grid"], report["nlc"]) < 1
    ):
        raise ValueError("Invalid isolated result")


def verify_mono(doc, folder, uid, stamp, saved=None):
    path = folder / (uid + ".json")
    row = read(path, saved if saved else digest(path))
    if (
        row["plan"] != stamp
        or row["orientation"] != uid
        or row["data"] != DESIGN
        or digest(folder / (uid + ".npy")) != row["array"]
    ):
        raise ValueError("Unverified density")
    isolated(doc, uid, row["report"])
    return row


def validate_frame(doc, record, pose, row, zero):
    p = record["poses"][pose]
    n = len(doc["monomers"][record["left"]]["z"])
    energies = [zero[p[k]] for k in ("a", "b")]
    if (
        row["key"] != record["key"]
        or row["pair"] != record["pair"]
        or row["pose"] != pose
        or row["orientation"] != [p["a"], p["b"]]
        or row["n"] != n
        or row["initial"] not in ("fragment", "default")
        or bool(row["initial_failure"]) != (row["initial"] == "default")
        or row["monomers"] != energies
        or not abs(row["interaction"] - (row["energy"] - sum(energies)) * 627.5094740631) < 1e-8
    ):
        raise ValueError("Inconsistent label identity, initial state or energy subtraction")
    _, net = validate(row, row, record["basis"], LIMITS)
    if not abs(net - row["translation"]) < 1e-12:
        raise ValueError("Inconsistent translation check")


def verify_pair(doc, i, zero, stamp, item):
    record = doc["records"][i]
    if (
        item["data"] != DESIGN
        or item["plan"] != stamp
        or item["index"] != i
        or item["pair"] != record["pair"]
        or item["split"] != record["split"]
        or len(item["values"]) != 3
    ):
        raise ValueError("Different design or incomplete scan")
    for j, row in enumerate(item["values"]):
        validate_frame(doc, record, j, row, zero)
        if not 0 < row["pool"] <= CAPACITY:
            raise ValueError("Unexpected memory budget")


def discrepancy(new, old):
    if any(new[k] != old[k] for k in ("key", "pair", "pose", "orientation", "n", "nao")):
        raise ValueError("Comparison on different geometries")
    errors = dict(
        energy=abs(new["interaction"] - old["interaction"]),
        force=float(np.linalg.norm(np.subtract(new["force"], old["force"]))),
    )
    if any(not 0 <= v <= LIMITS[k] for k, v in errors.items()):
        raise ValueError(("Disagreement", errors))
    return errors


def load(root, part, receipt, stamp, *, allow_confirm=False):
    if part == "confirm" and not allow_confirm:
        raise ValueError("Confirmation is separate from training")
    d = read(root / "records/design.json", DESIGN)
    plan = read(root / "evidence/plan.json", stamp)
    record = read(root / "qm" / (part + ".json"), receipt)
    group, refs = sources(d, plan["counts"])
    table = read(root / "qm/isolated.json", record["isolated"])
    if (
        record["indices"] != group[part]
        or record["plan"] != stamp
        or table["plan"] != stamp
        or record["split"] != part
        or set(table["files"]) != {k for lst in refs.values() for k in lst}
        or set(record["files"]) != {str(i) for i in group[part]}
    ):
        raise ValueError("Unmatched ledger")
    energies = {}
    for uid in refs[part]:
        row = verify_mono(d, root / "qm/isolated", uid, stamp, table["files"][uid])
        energies[uid] = row["report"]["energy"]
    rows = []
    for i in group[part]:
        f = root / "qm" / part / (str(i) + ".json")
        item = read(f, record["files"][str(i)])
        verify_pair(d, i, energies, stamp, item)
        rows.append(item["values"])
    e = np.array([[v["interaction"] for v in t] for t in rows])
    force = np.array([[v["force"] for v in t] for t in rows])
    return group[part], e, force
