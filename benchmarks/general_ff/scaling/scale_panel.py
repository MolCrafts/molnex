"""Lock new, unrelated structures before large-scale training, then join frozen references."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import copy
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import chemistry
import qm_geometry
import scaffold_registry as registry
from census_all import existing
from chemistry import features, mapped_mol
from mbis import MbisRecord
from packed import sha
from prepare_all import catalogue, entries
from reference import points
from train import read_json, save_json

SHARD = 7
SCALES = (1.0, 1.2, 1.6, 2.0)


def alt_geometry(mol):
    try:
        chemistry.relax(mol, 137)
    except chemistry.TypingError:
        return None, "missing MMFF"
    except chemistry.EmbeddingError:
        return None, "embedding"
    except chemistry.RelaxationError:
        return None, "MMFF convergence"
    x = mol.coords
    x, _ = mp.op.center_points(x)
    if qm_geometry.findings(mol, x):
        return None, "geometry"
    return dict(x=x.tolist()), None


def independent_group(key, native_table, known):
    """Return the MolPy key for a new, unambiguous held-out scaffold."""
    if native_table:
        return key if registry.partition(key, known, set()) == "new_held" else None
    if int(key[:8], 16) / 2**32 < 0.8:
        raise ValueError("Invalid historical holdout")
    group = registry.eligible(key, registry.HELD)
    return None if group in known else group


def select(root, index):
    source, folder, book = catalogue(root, SHARD, index)
    native_table = "molpy" in book
    known, blocked, _ = existing(root, native=native_table)
    known = known | blocked if native_table else registry.project(known | blocked)
    used = Counter()
    extra = Counter()
    errors = {}
    panel = []
    dest = root / "external"
    dest.mkdir(exist_ok=True)
    locked = dest / "selection.json"
    if locked.exists():
        raise FileExistsError(locked)
    for row, part, heavy, maximum in entries(folder, index):
        uid, smiles, key, net, n, e = row
        if part != "new_held" or abs(net) > 1 or maximum > 17:
            continue
        if 8 <= n <= 18 and heavy <= 10:
            band = "small"
        elif 19 <= n <= 34 and 11 <= heavy <= 16:
            band = "medium"
        else:
            continue
        group = f"{band}_{net}"
        if used[group] >= 32:
            continue
        native = independent_group(key, native_table, known)
        if native is None:
            continue
        mol = mapped_mol(smiles)
        z = chemistry.numbers(mol)
        if (
            (n, e) != (len(z), mol.n_bonds)
            or chemistry.group_key(mol) != native
            or chemistry.net_charge(mol) != net
            or max(z) != maximum
            or sum(t > 1 for t in z) != heavy
        ):
            raise ValueError("Unexpected structure")
        alt = None
        if extra[group] < 8:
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
        used[group] += 1
        if len(panel) == 192:
            break
    if (
        len(panel) != 192
        or len(used) != 6
        or set(used.values()) != {32}
        or sum(extra.values()) != 48
    ):
        raise ValueError((used, extra))
    summary = dict(
        records=panel,
        census=book["files"],
        source=source,
        selection=dict(used),
        extra=dict(extra),
        failures=errors,
        molpy=mp.__version__,
        extension=sha(Path(mp._core.__file__)),
        geometry_sha256=sha(Path(qm_geometry.__file__)),
        registry=registry.INDEX,
        namespace="molpy" if native_table else "historical",
        code=sha(Path(__file__)),
    )
    save_json(summary, locked)
    (dest / "selection.sha256").write_text(sha(locked) + "  selection.json\n")
    print(sha(locked), dict(used), dict(extra), errors)


def prepare(root, h5):
    folder = root / "external"
    selection = folder / "selection.json"
    book = read_json(selection)
    target = folder / "panel.json"
    if target.exists():
        raise FileExistsError(target)
    if (
        sha(selection) != (folder / "selection.sha256").read_text().split()[0]
        or book["code"] != sha(Path(__file__))
        or book["extension"] != sha(Path(mp._core.__file__))
        or book["geometry_sha256"] != sha(Path(qm_geometry.__file__))
        or book["registry"] != registry.INDEX
        or sha(h5) != book["source"]["hdf5_sha256"]
    ):
        raise ValueError("Changed selection or HDF5")
    grids = {}
    flagged = {}
    with h5py.File(h5) as f:
        for r in book["records"]:
            uid = r["uid"]
            raw = f[uid]
            mol = mapped_mol(r["smiles"])
            density = MbisRecord(raw, r["smiles"], r["z"], r["net"])
            x = density.x
            r.update(x=x.tolist(), reference=density.reference())
            for name in ("base", "alt"):
                if name == "alt" and not r["alt"]:
                    continue
                y = x if name == "base" else np.array(r["alt"]["x"])
                # Selection is already sealed. Keep the original cohort for paired scoring.
                issues = qm_geometry.findings(mol, y)
                if issues:
                    flagged[f"{uid}_{name}"] = issues
                for s in SCALES:
                    grids[f"{uid}_{name}_{s}"] = points(r["z"], y, (s,), count=80, phase=0.31)
    if len(grids) != 960:
        raise ValueError("Missing probes")
    np.savez(folder / "points.npz", **grids)
    panel = dict(
        records=book["records"],
        selection=sha(selection),
        geometry_findings=flagged,
        points_sha256=sha(folder / "points.npz"),
        origin="geometric centre",
        scales=SCALES,
        grid_level=4,
        spin=0,
        method="density-fitted RKS PBE0/def2-TZVPD",
    )
    target.write_text(json.dumps(panel, allow_nan=False, separators=(",", ":")))
    (folder / "panel.sha256").write_text(sha(target) + "  panel.json\n")
    print(sha(target), len(panel["records"]), len(grids))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("select", "prepare"))
    p.add_argument("path", type=Path)
    args = p.parse_args()
    if args.action == "select":
        select(args.root, args.path)
    else:
        prepare(args.root, args.path)
