"""Re-read split-specific frozen Coulomb and moment receipts without a QC runtime."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from medium_contacts import ledger as contacts
from rigid_force.references import digest, read

SPEC = "d5520d2ce70e75d241385bcfbdf924b7e5753d95bfd01a506748f7fc2dfac8da"
PLAN = "59a9c7dcd1f33b28e3fb6a63d3c326d30e588723f89258eaf7d6021fb2ff1097"
ISOLATED = "417ea31e6add50c5bb376384149111af52b20de9919c9b01933f8f116d14f0ab"
PROGRAM = "3bccfc6435f22e61ca44451880317fa740b937aaf56a7d1e80b8232daa80d020"
COUNTS = dict(fit=2432, dev=320, confirm=384)
KCAL = 627.5094740631


def check(ok, why):
    if not ok:
        raise ValueError(why)


def check_request(split, seal):
    check(split in COUNTS, "Unknown split")
    if split == "confirm":
        check(isinstance(seal, str) and len(seal) == 64, "Missing prediction lock")
    else:
        check(seal is None, "Wrong target partition")


def verification(root, token, split, seal):
    check_request(split, seal)
    proof = read(root / "evidence/approval.json", token)
    check(
        proof["spec"] == SPEC == digest(root / "evidence/spec.md")
        and proof["densities"] == ISOLATED
        and proof["plan"] == PLAN
        and proof["design"] == contacts.DESIGN
        and proof["agreement"]["maximum"] <= 0.01
        and proof["agreement"]["rmse"] <= 0.005
        and proof["agreement"]["implementation"] <= 1.0e-6
        and len(proof["checks"]) == 6
        and len(proof["receipts"]) == 12,
        "Unapproved reference",
    )
    here = Path(__file__).parent
    for key, file in (("program", "approval"), ("basis", "basis"), ("projection", "project")):
        check(proof[key] == digest(here / (file + ".py")), "Calibration source drift")
    check(digest(here / "batch.py") == PROGRAM, "Production source drift")
    if split == "confirm":
        lock = read(root / "evidence/predictions.json", seal)
        check(
            lock["split"] == split
            and lock["source"] == ISOLATED
            and lock["protocol"] == SPEC
            and lock["plan"] == PLAN
            and lock["pairs"] == 384
            and lock["rows"] == 1152
            and len(lock["manifest"]) == 64
            and lock["arrays"] == digest(root / "evidence/predictions.npz"),
            "Incompatible predictions",
        )
    return dict(plan=PLAN, spec=SPEC, program=PROGRAM, receipt=seal, split=split, approval=token)


def checked_frame(j, p, r):
    x, y, z, u = r["terms"]
    c = r["coulomb"]
    check(
        j == r["pose"]
        and all(p[k] == r[k] for k in ("a", "b", "shift", "nearest"))
        and np.isfinite([x, y, z, u, c]).all()
        and x > 0
        and y < 0
        and z < 0
        and u > 0
        and abs((x + y + z + u) * KCAL - c) < 1.0e-9
        and 0 <= r["residual"] < 1.0e-8
        and 0 <= r["reciprocity"] < 1.0e-6,
        "Invalid pose, electrostatic terms or projection residual",
    )
    return c


def extract(root, parent, doc, split, code, approval, seal=None):
    signature = verification(root, approval, split, seal)
    path = root / "qm" / split
    idx = read(path / "index.json", code)
    groups, allowed = contacts.sources(doc, COUNTS)
    keys = set(allowed[split])
    order = groups[split]
    check(
        all(idx[k] == v for k, v in signature.items())
        and idx["source"] == ISOLATED
        and idx["seconds"] > 0
        and set(idx["own"]) == keys
        and set(idx["pairs"]) == set(map(str, order))
        and len(order) == COUNTS[split],
        "Missing or unexpected labels",
    )
    iso = read(parent / "qm/isolated.json", ISOLATED)
    check(iso["plan"] == PLAN and iso["split"] == "isolated", "Density origin")
    dipoles = {}
    for k, stamp in idx["own"].items():
        orient = doc["orientations"][k]
        rec = read(path / "own" / (k + ".json"), stamp)
        dm = contacts.verify_mono(doc, parent / "qm/isolated", k, PLAN, iso["files"][k])
        check(
            rec["signature"] == signature
            and k == rec["key"]
            and orient["id"] == rec["identity"]
            and rec["source"] == dm["array"]
            and rec["density"] == iso["files"][k]
            and rec["seconds"] > 0
            and len(rec["dipole_D"]) == 3
            and rec["projection"]
            and np.isfinite(rec["dipole_D"] + rec["projection"]).all()
            and all(0 <= v < 1e-7 for v in rec["errors"].values()),
            "Invalid monomer or source",
        )
        dipoles[k] = rec["dipole_D"]
    rows = []
    info = dict(
        max_residual=0.0,
        max_reciprocity=0.0,
        pairs=len(order),
        orientations=len(keys),
        seconds=idx["seconds"],
    )
    for i in order:
        rec = doc["records"][i]
        data = read(path / "pairs" / f"{i}.json", idx["pairs"][str(i)])
        refs = {p[k]: idx["own"][p[k]] for p in rec["poses"] for k in ("a", "b")}
        check(
            data["signature"] == signature
            and data["number"] == i
            and data["key"] == rec["key"]
            and data["pair"] == rec["pair"]
            and rec["split"] == split
            and data["orientations"] == refs
            and data["seconds"] > 0
            and len(data["values"]) == len(rec["poses"]) == 3,
            "Changed record or order",
        )
        for j, (p, r) in enumerate(zip(rec["poses"], data["values"], strict=True)):
            rows.append(checked_frame(j, p, r))
            for key in ("residual", "reciprocity"):
                info["max_" + key] = max(info["max_" + key], r[key])
    return order, np.array(rows), dipoles, info
