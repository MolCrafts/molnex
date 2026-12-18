"""Select the second geometry once per graph, before any QM label is calculated."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np
from scale_panel import SCALES, alt_geometry

from chemistry import mapped_mol
from conditioned.table import coordinates
from consensus.distinct import symmetric
from medium.validate_reference import checked, digest, read
from production.validation_panel import BANDS, REGISTER
from reference import points
from train import save_json

PRIMARY = "f4aba577abd73d69e9efca4d85a54d8a88e6b7fc38d95e69277bd76131581778"


def qualify(row):
    mol = mapped_mol(row["smiles"])
    pose, error = alt_geometry(mol)
    info = dict(uid=row["uid"], net=row["net"], group=row["group"])
    if error is not None:
        return dict(**info, reason=error)
    if [a["atomic_number"] for a in mol.atoms] != row["z"]:
        raise ValueError("Atom order changed")
    try:
        coordinates(pose["x"], mol)
    except ValueError as exc:
        return dict(**info, reason=str(exc))
    delta, n = symmetric(row["smiles"], row["z"], pose["x"], [row["x"]])
    if not np.isfinite(delta):
        raise ValueError("Nonfinite RMSD")
    return dict(
        **info,
        x=pose["x"],
        rmsd=float(delta),
        permutations=n,
        reason="eligible" if delta >= 0.2 else "similar",
    )


def choose(results, limit=96):
    """Preserve charge balance and use only the predeclared stable sort key."""

    def rank(r):
        return hashlib.sha256(f"general-ff-22|alternate|{r['uid']}".encode()).digest()

    if len({r["uid"] for r in results}) != len(results) or len(
        {r["group"] for r in results}
    ) != len(results):
        raise ValueError("Duplicate graph or scaffold")
    return [
        r
        for net in (-1, 0, 1)
        for r in sorted(
            [s for s in results if s["net"] == net and s["reason"] == "eligible"], key=rank
        )[:limit]
    ]


def prepare(root):
    base = root / "independent"
    source = read(checked(base / "panel.json", PRIMARY))
    checked(root / "evidence/acceptance.md", REGISTER)
    checked(base / "points.npz", source["points_sha256"])
    checked(base / "selection.json", source["selection"])
    source_rows = source.pop("records")
    if (
        Counter(r["band"] for r in source_rows) != BANDS
        or source["acceptance"] != REGISTER
        or source["scales"] != list(SCALES)
    ):
        raise ValueError("Unexpected primary sample")
    parent = {r["uid"]: r for r in source_rows}
    dst = root / "alternate"
    dst.mkdir(exist_ok=True)
    target = dst / "panel.json"
    if target.exists():
        raise FileExistsError(target)
    selection = dst / "selection.json"
    results = []
    for row in source_rows:
        results.append(qualify(row))
        if len(results) % 128 == 0:
            print("embedded", len(results), flush=True)
    selected = choose(results)
    save_json(
        dict(
            program=digest(Path(__file__)),
            source=PRIMARY,
            molpy=mp.__version__,
            results=results,
            selected=[r["uid"] for r in selected],
        ),
        selection,
    )
    (dst / "selection.sha256").write_text(digest(selection) + "  selection.json\n")
    print(Counter(r["reason"] for r in results), Counter(r["net"] for r in selected))
    rows = []
    grids = {}
    for sample in selected:
        uid = sample["uid"]
        entry = dict(parent[uid], x=sample["x"], rmsd=sample["rmsd"])
        del entry["reference"]  # Source MBIS labels do not describe this conformer.
        rows.append(entry)
        for s in SCALES:
            grids[f"{uid}_base_{s}"] = points(
                entry["z"], np.array(entry["x"]), (s,), count=80, phase=0.31
            )
    np.savez(dst / "points.npz", **grids)
    panel = dict(
        source,
        records=rows,
        primary=PRIMARY,
        selection=digest(selection),
        points_sha256=digest(dst / "points.npz"),
    )
    target.write_text(json.dumps(panel, allow_nan=False, separators=(",", ":")))
    (dst / "panel.sha256").write_text(digest(target) + "  panel.json\n")
    print(digest(selection), digest(target), len(rows), len(grids))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    prepare(p.parse_args().root)
