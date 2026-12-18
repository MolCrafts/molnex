"""Read THEMol TorsionScan, selecting a single constraint series per independent scaffold."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import scaffold_registry as registry
import scaffold_spice
from bonded_profiles import census, frozen
from chemistry import group_key, mapped_mol, nonlinear_angles
from deformation import dataset
from field_response.common import digest, read, require, save

SPEC = "714a43d83617f928e1456df603de56851f0c4820cd69b3189cd1aa4cbbbc2a4f"
EXCLUDED = "5bfb805bdd7856182fdfd8435bca3faf8a944b06ed851fa4ecc9853a054bc90c"
FILES = {
    42: (
        "99376161b599447d5c34c7e7ab3eff4271df0f58df47598ae4d45c56439a6327",
        "8f219b05fd4d5783b827bc7236e03ced043d5da9d8812fc1f26aff2eac8752d3",
    ),
    46: (
        "da8c761eee3750034d9a81de3db34ffe1dfed1bb7709ab7bf950157a8434db78",
        "6285a78e3670068a15233b573d02e75675e9f6773ab40d9258d06f6bc78ef961",
    ),
}


def screen(mol, x, z, bonds):
    if dataset.screen(z, bonds, x)["frames"]:
        return "covalent"
    angles = nonlinear_angles(mol)
    if angles:
        sine, _ = mp.Box(mp.core.Cell.undefined()).bond_angle_components(x, angles)
        if np.any(sine < 0.04):
            return "near_linear"
    return None


def coordinates(g, row):
    nf = row["frames"]
    require(
        g["mapped_isomeric_smiles"].asstr()[()] == row["smiles"]
        and g["atomic_numbers"][()].flatten().tolist() == row["z"]
        and g["torsion_atom_indices"][()].tolist() == row["axis"]
        and len(g) == nf + 4,
        "Mismatched graph",
    )
    x = np.stack([g[f"constraint {j}/coords"][()] for j in range(nf)])
    require(
        x.shape == (nf, len(row["z"]), 3) and x.dtype == np.float64 and np.isfinite(x).all(),
        "Invalid coordinates",
    )
    return mp.op.center_points(x)[0]


def label(g, row):
    x = coordinates(g, row)
    e, f = (
        np.array([g[f"constraint {j}/{k}"][()] for j in range(len(x))])
        for k in ("energy", "forces")
    )
    require(
        e.shape == (len(x),)
        and x.shape == f.shape
        and np.isfinite(e).all()
        and np.isfinite(f).all()
        and e.dtype == f.dtype == np.float64,
        "Invalid labels",
    )
    return x, e - e.mean(), f


def partition(group):
    """Assign only unseen scan scaffolds, using a dedicated native hash domain."""
    if group in scaffold_spice.index():
        return "excluded"
    value = hashlib.sha256(b"molpy-scan-v1|" + registry.raw_key(group)).digest()
    u = int.from_bytes(value[:8], "big") / 2**64
    split = "fit" if u < 0.64 else "dev" if u < 0.80 else "confirmation"
    role = registry.FIT if split == "fit" else registry.HELD
    return split if registry.allowed(group, role) else "excluded"


def choose(root, base, source, side, prior, extra):
    require(digest(root / "evidence/spec.md") == SPEC, "Different plan")
    first = read(prior, census.ROSTER)
    occupied = {v["group"] for k in ("calibration", "confirmation") for v in first[k]}
    occupied.update(r["group"] for r in read(extra, EXCLUDED)["rows"])
    occupied = registry.project(occupied)
    limits = {"fit": 8192, "dev": 1024} if side == 42 else {"confirmation": 1024}
    rows = {k: [] for k in limits}
    s = source / f"TorsionScan-{side}"
    path = base / "source" / f"torsion_{side}.h5"
    require(
        digest(s / "index.csv") == FILES[side][1] and digest(path) == FILES[side][0],
        "Changed inputs",
    )
    with (s / "index.csv").open() as f:
        index = list(csv.DictReader(f))
    n = 64 if side == 42 else 128
    old = {i * (len(index) // n) for i in range(n)}
    old.update(int(i * (len(index) - 1) / (n - 1)) for i in range(n))
    index = [r for i, r in enumerate(index) if i not in old]
    index.sort(key=lambda r: hashlib.sha256(("143|" + r["uuid"]).encode()).digest())
    stats = Counter()
    seen = set()
    with h5py.File(path, "r", rdcc_nbytes=64 * 1024**2) as db:
        for i, record in enumerate(index):
            if all(len(rows[k]) >= limit for k, limit in limits.items()):
                break
            m = int(record["num_constraints"])
            if m < 6:
                stats["few_frames"] += 1
                continue
            name = record["uuid"]
            smiles = record["mapped_isomeric_smiles"]
            try:
                mol = mapped_mol(smiles)
            except ValueError:
                stats["invalid_graph"] += 1
                continue
            reason = census.domain(mol)
            if reason:
                stats[reason] += 1
                continue
            group = group_key(mol)
            if group in occupied or group in seen:
                stats["excluded" if group in occupied else "duplicate"] += 1
                continue
            split = partition(group)
            if split not in limits or len(rows[split]) >= limits[split]:
                stats["other_partition"] += 1
                continue
            z = [a["atomic_number"] for a in mol.atoms]
            bonds = [[b.itom.row, b.jtom.row] for b in mol.bonds]
            axis = json.loads(record["torsion_indices"])
            require(
                len(axis) == 4
                and len(set(axis)) == 4
                and all(
                    mol.bond_between(mol.atoms[a], mol.atoms[b]) is not None
                    for a, b in zip(axis, axis[1:], strict=False)
                ),
                "Wrong torsion mapping",
            )
            row = dict(
                uid=name,
                smiles=smiles,
                group=group,
                z=z,
                bonds=bonds,
                axis=axis,
                frames=m,
                split=split,
            )
            x = coordinates(db[name], row)
            problem = screen(mol, x, z, bonds)
            if problem:
                stats[problem] += 1
                continue
            seen.add(group)
            rows[split].append(row)
            if len(seen) % 512 == 0:
                print(side, i, {k: len(v) for k, v in rows.items()}, flush=True)
    counts = {k: [len(v), sum(r["frames"] for r in v)] for k, v in rows.items()}
    require(
        len(seen) == sum(v[0] for v in counts.values())
        and all(v[0] >= 256 for v in counts.values()),
        "Insufficient unique scans",
    )
    print(
        counts,
        stats,
        save(
            root / f"records/scans-{side}.json",
            dict(
                spec=SPEC,
                program=digest(__file__),
                source=FILES[side],
                exclusions=[census.ROSTER, EXCLUDED],
                counts=counts,
                skipped=dict(stats),
                molpy=mp.__version__,
                preprocessing=frozen.native(),
                records=rows,
            ),
        ),
        flush=True,
    )


def panel(root, split):
    side = 46 if split == "confirmation" else 42
    path = root / f"records/scans-{side}.json"
    if digest(path) == frozen.SCAN_PANELS[side]:
        doc = read(path, frozen.SCAN_PANELS[side])
        require(frozen.historical(doc, "scans.py"), "Changed scan origin")
    else:
        doc = read(path)
        require(
            doc.get("program") == digest(__file__) and doc.get("preprocessing") == frozen.native(),
            "Changed MolPy scan origin",
        )
    require(
        doc["spec"] == SPEC and doc["source"] == list(FILES[side]),
        "Changed selection",
    )
    if side == 46:
        lock = read(root / "records/lock.json")
        require(lock["held"] == digest(path) and lock["models"], "Missing confirmation lock")
    return doc["records"][split], side


def extract(root, base, split):
    rows, side = panel(root, split)
    path = base / "source" / f"torsion_{side}.h5"
    dest = base / split
    require(digest(path) == FILES[side][0], "Different source")
    dest.mkdir()
    frames = np.cumsum([0] + [r["frames"] for r in rows])
    atoms = np.cumsum([0] + [r["frames"] * len(r["z"]) for r in rows])

    def new(k, shape):
        return np.lib.format.open_memmap(
            dest / (k + ".npy"), mode="w+", dtype=np.float64, shape=shape
        )

    x, f, e = (
        new("x", (int(atoms[-1]), 3)),
        new("f", (int(atoms[-1]), 3)),
        new("e", (int(frames[-1]),)),
    )
    summary = []
    with h5py.File(path, "r") as h:
        for i, r in enumerate(rows):
            co, en, fo = label(h[r["uid"]], r)
            x[atoms[i] : atoms[i + 1]] = co.reshape(-1, 3)
            f[atoms[i] : atoms[i + 1]] = fo.reshape(-1, 3)
            e[frames[i] : frames[i + 1]] = en
            net, torque = mp.op.force_resultants(co, fo)
            summary.append(
                (
                    np.ptp(en),
                    np.sqrt(np.mean(fo**2)),
                    mp.op.vector_lengths(net).max(),
                    mp.op.vector_lengths(torque).max(),
                )
            )
            if i % 1024 == 0:
                print(split, i, flush=True)
    for dst in (x, e, f):
        dst.flush()
    record = dict(
        program=digest(__file__),
        panel=digest(root / f"records/scans-{side}.json"),
        quantiles=[0, 0.5, 0.95, 1],
        columns=["barrier", "force", "net", "torque"],
        stats=np.quantile(summary, [0, 0.5, 0.95, 1], axis=0).tolist(),
        graphs=len(rows),
        frames=len(e),
        atoms=len(f),
        arrays={k.name: digest(k) for k in dest.glob("*.npy")},
    )
    print(split, record["stats"], save(root / f"records/{split}-targets.json", record), flush=True)


class Scans:
    def __init__(self, root, base, split):
        self.rows, side = panel(root, split)
        proof = frozen.target_record(
            root / f"records/{split}-targets.json", "scan", split, __file__
        )
        require(
            proof["panel"] == digest(root / f"records/scans-{side}.json")
            and all(digest(base / split / k) == v for k, v in proof["arrays"].items()),
            "Changed data",
        )
        self.x, self.e, self.f = (
            np.load(base / split / (k + ".npy"), mmap_mode="r", allow_pickle=False)
            for k in ("x", "e", "f")
        )
        self.frames = np.cumsum([0] + [r["frames"] for r in self.rows])
        self.atoms = np.cumsum([0] + [r["frames"] * len(r["z"]) for r in self.rows])

    def __getitem__(self, i):
        lo, hi = self.atoms[i : i + 2]
        a, b = self.frames[i : i + 2]
        return (
            self.x[lo:hi].reshape(b - a, -1, 3),
            self.e[a:b],
            self.f[lo:hi].reshape(b - a, -1, 3),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base"):
        p.add_argument(k, type=Path)
    cmd = p.add_subparsers(dest="cmd", required=True)
    c = cmd.add_parser("select")
    c.add_argument("source", type=Path)
    c.add_argument("side", type=int, choices=tuple(FILES))
    for k in ("prior", "extra"):
        c.add_argument(k, type=Path)
    cmd.add_parser("labels").add_argument("split", choices=("fit", "dev", "confirmation"))
    a = p.parse_args()
    if a.cmd == "select":
        choose(a.root, a.base, a.source, a.side, a.prior, a.extra)
    else:
        extract(a.root, a.base, a.split)
