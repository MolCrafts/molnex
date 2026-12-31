"""Pre-registered panel for effective charges, separate from all previous QM panels."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import copy
from pathlib import Path

import h5py
import molpy as mp
import numpy as np
from census_all import existing
from large_data import PANEL_ALL, SPLIT_ALL, verified
from prepare_all import catalogue, entries
from scale_panel import SCALES, alt_geometry

import chemistry
import scaffold_registry as registry
from chemistry import features, mapped_mol
from mbis import MbisRecord
from packed import sha
from reference import points
from train import read_json, save_json

SHARD = 6
COUNTS = (48, 16)
LABELS = {f"{m}_{q}" for m in ["small", "medium"] for q in [-1, 0, 1]}


def select(root, index):
    source, folder, book = catalogue(root, SHARD, index)
    split = read_json(verified(root, "split-all.json", SPLIT_ALL))
    prev = read_json(verified(root / "external", "panel.json", PANEL_ALL))
    diagnostic = read_json(verified(root, "diagnostic.json", split["diagnostic"]))["records"]
    known, blocked, _ = existing(root)
    blocked.update(r["group"] for r in prev["records"])
    known = registry.project(known | blocked)
    originals, extra, errors = Counter(), Counter(), {}
    panel = []
    for row, section, heavy, max_z in entries(folder, index):
        uid, smiles, key, net, n, e = row
        if section != "new_held" or abs(net) > 1 or max_z > 17:
            continue
        if 8 <= n <= 18 and heavy <= 10:
            band = "small"
        elif 19 <= n <= 34 and 11 <= heavy <= 16:
            band = "medium"
        else:
            continue
        group = f"{band}_{net}"
        if originals[group] >= COUNTS[0]:
            continue
        native = registry.eligible(key, registry.HELD)
        if native is None or native in known:
            continue
        mol = mapped_mol(smiles)
        z = [a["atomic_number"] for a in mol.atoms]
        if (
            (n, e, max_z, heavy) != (len(z), mol.n_bonds, max(z), sum(t > 1 for t in z))
            or not registry.matches(mol, key)
            or chemistry.net_charge(mol) != net
            or int(key[:8], 16) / 2**32 < 0.8
        ):
            raise ValueError(f"Bad graph {uid}")
        alt = None
        if extra[group] < COUNTS[1]:
            alt, reason = alt_geometry(copy(mol))
            if reason:
                errors[uid] = reason
            else:
                extra[group] += 1
        panel.append(
            dict(
                uid=uid,
                smiles=smiles,
                group=key,
                net=net,
                z=z,
                band=band,
                alt=alt,
                graph={k: v.tolist() for k, v in features(mol).items()},
            )
        )
        known.add(native)
        originals[group] += 1
        if len(panel) == COUNTS[0] * len(LABELS):
            break
    for stat, n in zip((originals, extra), COUNTS, strict=True):
        if stat != dict.fromkeys(LABELS, n):
            raise ValueError((stat, n))
    overlap = dict(
        diagnostic_uuids=len({r[1] for r in diagnostic} & {r["uid"] for r in panel}),
        diagnostic_scaffolds=len({r[3] for r in diagnostic} & {r["group"] for r in panel}),
        previous_qm_scaffolds=len(blocked & {r["group"] for r in panel}),
    )
    if overlap["previous_qm_scaffolds"] or len({r["group"] for r in panel}) != len(panel):
        raise ValueError("Repeated QM scaffold")
    print(dict(originals), dict(extra), errors, overlap, flush=True)
    return dict(
        records=panel,
        census=book["files"],
        source=source,
        split=SPLIT_ALL,
        selection=dict(originals),
        extra=dict(extra),
        failures=errors,
        overlap=overlap,
        molpy=mp.__version__,
        code=sha(Path(__file__)),
    )


def prepare(root, src):
    folder = root / "probes"
    folder.mkdir(exist_ok=True)
    selection = folder / "selection.json"
    target = folder / "panel.json"
    if target.exists():
        raise FileExistsError(target)
    if not selection.exists():
        save_json(select(root, src / "index.csv"), selection)
        (folder / "selection.sha256").write_text(sha(selection) + "  selection.json\n")
    book = read_json(
        verified(folder, "selection.json", (folder / "selection.sha256").read_text().split()[0])
    )
    if book["code"] != sha(Path(__file__)):
        raise ValueError("Selection program changed")
    spec = book["source"]
    h5 = verified(src, spec["hdf5"], spec["hdf5_sha256"])
    grids = {}
    with h5py.File(h5) as f:
        for r in book["records"]:
            uid = r["uid"]
            raw = f[uid]
            density = MbisRecord(raw, r["smiles"], r["z"], r["net"])
            x = density.x
            r.update(x=x.tolist(), reference=density.reference())
            for kind in ("base", "alt"):
                if kind == "alt" and not r["alt"]:
                    continue
                y = x if kind == "base" else np.array(r["alt"]["x"])
                for s in SCALES:
                    grids[f"{uid}_{kind}_{s}"] = points(r["z"], y, (s,), count=80, phase=0.31)
    if len(grids) != sum(COUNTS) * len(LABELS) * len(SCALES):
        raise ValueError("Missing grids")
    np.savez(folder / "points.npz", **grids)
    panel = dict(
        records=book["records"],
        selection=sha(selection),
        points_sha256=sha(folder / "points.npz"),
        origin="geometric centre",
        scales=SCALES,
        grid_level=4,
        spin=0,
        method="density-fitted RKS PBE0/def2-TZVPD",
    )
    target.write_text(json.dumps(panel, allow_nan=False, separators=(",", ":")))
    (folder / "panel.sha256").write_text(sha(target) + "  panel.json\n")
    print(sha(selection), sha(target), len(panel["records"]), len(grids))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("shard", type=Path)
    args = cli.parse_args()
    prepare(args.root, args.shard)
