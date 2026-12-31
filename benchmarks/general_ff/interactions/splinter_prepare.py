"""Read only .xyz members, validate identity and geometry, and cache ordered data."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import multiprocessing
import tarfile
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

SOURCES = "f7376d935239d0c7b9ad1c4194f047a551196e29ae02d94e7162ec2267da87ac"
TEMPLATES = "9c67c3bd50af6cea823fbe2b5fd7f71b729efef396cb588bc4b09e82a834515d"
KINDS = ("random", "opt_raw", "opt_perturb")
COUNT = 1677830


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load(path, expected=None):
    if expected and digest(path) != expected:
        raise ValueError(f"Integrity failure {path}")
    return json.loads(path.read_text())


def records(path, other):
    # Never unpickle auxiliary files or extract archive paths on disk.
    with tarfile.open(path, "r:gz") as t:
        while (member := t.next()) is not None:
            t.members.clear()
            if member.isdir():
                continue
            if member.issym() and member.linkname == "../" + Path(member.name).name:
                # The archive includes classification indexes pointing at monomer pairs.
                # Count the aliases separately. Never open a link or an auxiliary pickle.
                other["index_aliases"] += 1
                continue
            if not member.isfile():
                raise ValueError("Nonregular member")
            if not member.name.endswith(".xyz"):
                other[Path(member.name).suffix] += 1
                continue
            prefix, pair, kind, name = member.name.split("/")
            if prefix not in ("dimerpairs", "dimerpairs_nonstandard") or kind not in KINDS:
                raise ValueError(f"Unexpected member {member.name}")
            yield pair, kind, name, t.extractfile(member).read(), prefix


def fields(name, raw):
    with mp.io.xyz.XyzReader(raw) as frames:
        frames.set_plain(True)
        (frame,) = frames
    meta = frame.meta["comment"].strip().split(",")
    if len(meta) != 25 or meta[0] + ".xyz" != name:
        raise ValueError("XYZ metadata")
    net, a, b = map(int, meta[1:4])
    if net != a + b:
        raise ValueError("Net charge")
    vals = [float(v) for v in meta[4:24]]
    if vals[1] != vals[6] or vals[11] != vals[16]:
        raise ValueError("Inconsistent scaled electrostatics")
    err = max(abs(vals[i] - sum(vals[i + 1 : i + 5])) for i in (0, 5, 10, 15))
    if not np.isfinite(vals).all() or err > 1e-7:
        raise ValueError("Inconsistent SAPT energies")
    symbols = [name.encode() for name in frame["atoms"]["element"]]
    return (a, b, int(meta[-1])), symbols, frame.coords.ravel().tolist(), vals[11], vals[1], err


def stretch(coords, mol):
    """Largest relative bond-length change, plus heavy-atom attachment check."""
    if mol["single"]:
        return np.zeros(len(coords)), np.zeros(len(coords), dtype=bool)
    ref = np.asarray(mol["x"])
    a, b = np.asarray(mol["pairs"]).T
    space = mp.Box(mp.core.Cell.undefined())
    base = space.bond_lengths(ref.astype(float, copy=False), mol["pairs"])
    coords = np.asarray(coords, dtype=float)
    diff = space.bond_lengths(coords, mol["pairs"])
    ratio = np.abs(diff / base - 1).max(1)
    # Flag transfer if a hydrogen is substantially closer to a different heavy atom.
    moved = np.zeros(len(coords), dtype=bool)
    z = np.array(mol["z"])
    heavy = np.where(z > 1)[0]
    i, j = np.concatenate([a, b]), np.concatenate([b, a])
    h = z[i] == 1
    if h.any():
        own = space.bond_lengths(coords, np.column_stack([i[h], j[h]]))
        near = space.pairwise_distances(coords[:, i[h]], coords[:, heavy]).min(2)
        moved = (own > near + 0.05).any(1)
    return ratio, moved


def process(task):
    folder, source, cache, index, row = task
    templates = load(folder / "templates.json", TEMPLATES)["monomers"]
    archive = source / row["name"]
    if digest(archive) != row["sha256"]:
        raise ValueError(f"Compressed archive mismatch {archive}")
    nonstandard = row["name"].startswith("dimerpairs_nonstandard")
    others = Counter()
    counts = Counter()
    reasons = Counter()
    issues = []
    summary = []
    norm = 0.0
    largest = 0.0
    out = cache / str(index)
    out.mkdir(exist_ok=True, parents=True)
    order = hashlib.sha256()
    transferred = {}
    total = kept = 0
    iterator = records(archive, others)
    for block, (pair, group) in enumerate(itertools.groupby(iterator, key=lambda rec: rec[0])):
        left, right = pair.split("_")
        names, geometries, meta = [], [], []
        if not nonstandard:
            a = templates["prot"].get(left)
            b = templates["lig"].get(right)
            if a is not None and b is not None:
                expected = [s.encode() for s in a["symbols"] + b["symbols"]]
                n = len(a["z"])
        for _, kind, name, raw, prefix in group:
            if prefix == "dimerpairs_nonstandard":
                key = f"{pair}/{kind}/{name}"
                if key in transferred:
                    raise ValueError("Repeated transfer record in an archive")
                transferred[key] = hashlib.sha256(raw).hexdigest()
                # Archive 9 also contains a copy of the nonstandard directory.
                # Only count the separate archive after matching every byte.
                if not nonstandard:
                    continue
            elif nonstandard:
                raise ValueError("Unexpected standard record in nonstandard archive")
            counts[kind] += 1
            total += 1
            order.update((pair + "/" + kind + "/" + name + "\n").encode())
            try:
                info, symbols, xyz, aug, jun, err = fields(name, raw)
                norm = max(norm, err)
                if nonstandard:
                    reasons["proton_transfer"] += 1
                    continue
                if "Htransferred" in name:
                    raise ValueError("Transferred proton in standard archive")
                if a is None or b is None:
                    raise ValueError("Missing monomer")
                if (a["net"], b["net"], n) != info:
                    raise ValueError("Template identity")
                if symbols != expected:
                    raise ValueError("Element order")
            except (ValueError, OSError) as exc:
                why = str(exc)
                reasons[why] += 1
                issues.append([pair, kind, name, why])
                continue
            names.append(name)
            geometries.append(xyz)
            meta.append((total - 1, KINDS.index(kind), aug, jun))
        if not names:
            continue
        coords = np.asarray(geometries).reshape(len(names), -1, 3)
        if not np.isfinite(coords).all() or len(set(names)) != len(names):
            raise ValueError("Non-finite geometry or repeated title")
        r0, m0 = stretch(coords[:, :n], a)
        r1, m1 = stretch(coords[:, n:], b)
        stretch_max = np.maximum(r0, r1)
        largest = max(largest, float(stretch_max.max()))
        moved = m0 | m1
        valid = (stretch_max <= 0.3) & ~moved
        metadata = np.array(meta)
        for k in np.flatnonzero(~valid):
            why = "H attachment" if moved[k] else "bond length"
            reasons[why] += 1
            issues.append([pair, KINDS[meta[k][1]], names[k], why, float(stretch_max[k])])
        if not valid.any():
            continue
        target = out / f"{block}.npz"
        np.savez(
            target,
            coords=coords[valid],
            names=np.asarray(names, dtype="S")[valid],
            meta=metadata[valid],
            stretch=stretch_max[valid],
        )
        kept += int(valid.sum())
        summary.append(dict(block=block, pair=pair, n=int(valid.sum()), sha256=digest(target)))
    if total != sum(reasons.values()) + kept:
        raise ValueError("Incomplete accounting")
    report = dict(
        archive=index,
        transferred=len(transferred),
        name=row["name"],
        source=row["sha256"],
        xyz_order=order.hexdigest(),
        other=others,
        total=total,
        eligible=kept,
        counts=counts,
        max_error=norm,
        max_stretch=largest,
        reasons=reasons,
        blocks=summary,
    )
    if transferred:
        save(transferred, folder / "audit" / f"transfer-{index}.json")
    save(issues, folder / "audit" / f"issues-{index}.json")
    save(report, folder / "audit" / f"archive-{index}.json")
    print(index, total, kept, dict(reasons), len(summary), norm, largest, flush=True)
    return report


def collect(folder):
    reports = [load(folder / "audit" / f"archive-{i}.json") for i in range(11)]
    duplicates = load(folder / "audit/transfer-9.json")
    if (
        [r["transferred"] for r in reports] != [0] * 9 + [2264, 2264]
        or duplicates != load(folder / "audit/transfer-10.json")
        or len(duplicates) != 2264
    ):
        raise ValueError("Nonstandard records do not match")
    counts = Counter()
    reasons = Counter()
    pairs = Counter()
    for r in reports:
        counts.update(r["counts"])
        reasons.update(r["reasons"])
        pairs.update(v["pair"] for v in r["blocks"])
    total = sum(r["total"] for r in reports)
    kept = sum(r["eligible"] for r in reports)
    result = dict(
        records=total,
        byte_identical_duplicates=len(duplicates),
        eligible=kept,
        types=counts,
        reasons=reasons,
        pairs=len(pairs),
        blocks=sum(pairs.values()),
        max_energy_error=max(r["max_error"] for r in reports),
        template=TEMPLATES,
        sources=SOURCES,
        code=digest(Path(__file__)),
        files={p.name: digest(p) for p in sorted((folder / "audit").glob("*.json"))},
    )
    save(result, folder / "audit.json")
    print(total, kept, len(pairs), counts, reasons)
    if total != COUNT or counts["random"] != 1520800 or kept + sum(reasons.values()) != total:
        raise ValueError("Unexpected corpus cardinality")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("folder", "source", "cache"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--parts", type=int, nargs="+", default=list(range(11)))
    args = cli.parse_args()
    source = load(args.folder / "source/book.json", SOURCES)
    rows = sorted(
        [r for r in source["files"] if r["name"].endswith(".tar.gz")], key=lambda r: r["name"]
    )
    if len(rows) != 11:
        raise ValueError("Missing input archive")
    tasks = [(args.folder, args.source, args.cache, i, rows[i]) for i in args.parts]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        pool.map(process, tasks)
    if sorted(args.parts) == list(range(11)):
        collect(args.folder)
