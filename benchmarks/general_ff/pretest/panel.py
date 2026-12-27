"""Small, deterministic development panels. No confirmation labels are opened.

Use the corpus runtime directory as the root. Put benchmarks/general_ff and
src on PYTHONPATH after the selected MolPy distribution. The historical
groups in signed rosters must be projected through the R157 MolPy registry.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import scaffold_registry as registry
import scaffold_spice as spice
from chemistry import group_key, nonlinear_angles
from molzoo.general_ff import chemistry
from molzoo.general_ff.supervision import Labels
from molzoo.general_ff.validation import digest, encode, read, require

INDEX = "general-ff-157-20261216T1840Z/resources/molpy-20261217-r2"
ROSTERS = {
    "spice": (
        "general-ff-140-20261216T1353Z/records/census.json",
        "cc683641ee9053b2374c7ae40e78e8f1b1878f5f82cd91cb0d59bc9a8d7cf986",
    ),
    "scan": (
        "general-ff-143-20261216T1500Z/records/scans-42.json",
        "29b6923da2ecf7077a4e0b06744828fdf7862de19f137b2cee73590d94034feb",
    ),
    "128": (
        "general-ff-128-20261215T2333Z/evidence/panel.json",
        "5bfb805bdd7856182fdfd8435bca3faf8a944b06ed851fa4ecc9853a054bc90c",
    ),
    "132": (
        "general-ff-132-20261216T0010Z/records/population.json",
        "cd2294daa1247f1e4ecf741f3589344c832e5490bd8f9fd2d3db9fe88f0bbc26",
    ),
    "46": (
        "general-ff-143-20261216T1500Z/records/scans-46.json",
        "ea735ac0c52af419856c6df25654c738d3759c0c9c183a7918891a3bd931001d",
    ),
    "152": (
        "general-ff-152-20261216T1723Z/records/fresh-panel.json",
        "2dc599376c454c518bb2df01b5a61932b9fd3b394cc6c5663431884baceec858",
    ),
    "156": (
        "general-ff-156-20261216T1827Z/records/fresh-panel.json",
        "fa02ef4ba4a0e031fcd922fdc93ac1645b463548c9b6b06d506333f56e63bbe3",
    ),
}
SOURCES = {
    "spice": ("spice2/SPICE-2.0.1.hdf5", 37_479_271_148),
    "scan": ("census/TorsionScan-42/torsion_42.h5", 6_842_060_936),
}
LIMITS = {"fit": 32, "dev": 12, "common": 64}
PREFIX = "pretest-v1|"
BOHR = 0.529177210903
KCAL = 627.5094740631


@dataclass(frozen=True)
class Item:
    domain: str
    split: str
    key: str
    uid: str
    row: dict


def _history(meta):
    # Census accepted + rejected reconstruct the R135 roster, including
    # R125. R157 replays R156, so its members must only be counted once.
    yield from meta["spice"]["records"]["confirmation"]
    yield from meta["spice"]["rejected"]
    yield from meta["128"]["rows"]
    yield from meta["132"]["graphs"]
    yield from meta["46"]["records"]["confirmation"]
    yield from meta["152"]["rows"]
    for domain in SOURCES:
        yield from meta["156"][domain]["rows"]


def _draw(runtime: Path):
    """Freeze candidates without examining any coordinates or references."""
    runtime = Path(runtime)
    root = runtime / INDEX
    groups = registry.Registry(root / registry.NAME, registry.INDEX)
    roles = spice._read(root / spice.NAME, spice.INDEX)
    meta = {tag: read(runtime / name, pin) for tag, (name, pin) in ROSTERS.items()}
    # Do not infer split from row["split"]. The R140 confirmation registry
    # also contains rows tagged dev by an earlier partition.
    native = Counter()
    ids = Counter()
    for row in _history(meta):
        native[groups.entry(row["group"])[0]] += 1
        ids[row["uid"]] += 1
    candidates = []
    for domain in SOURCES:
        for fold in ("fit", "dev"):
            for row in meta[domain]["records"][fold]:
                key, mask = groups.entry(row["group"])
                native[key] += 1
                ids[row["uid"]] += 1
                candidates.append((domain, fold, row, key, mask))

    bins = {(domain, split): [] for domain in SOURCES for split in LIMITS}
    for domain, fold, row, key, mask in candidates:
        if native[key] != 1 or ids[row["uid"]] != 1:
            continue
        if domain == "spice":
            expected = spice.FIT if fold == "fit" else spice.DEV
            if row["pool"] != f"extra_{fold}" or roles.get(key) != expected:
                continue
        elif key in roles:  # Also exclude unassigned PubChem scaffolds.
            continue
        if mask == 0:
            split = fold
        elif mask == registry.FIT and fold == "dev":
            split = "common"
        else:
            continue
        bins[domain, split].append(Item(domain, split, key, row["uid"], row))

    items = []
    counts = {}
    for (domain, split), pool in bins.items():
        pool.sort(key=lambda x: hashlib.sha256((PREFIX + x.key).encode()).digest())
        selected = pool[: LIMITS[split]]
        if split != "common":
            require(len(selected) == LIMITS[split], f"Insufficient {domain} {split} scaffolds")
        counts[f"{domain}/{split}"] = dict(
            eligible=len(pool),
            drawn=len(selected),
            drawn_frames=sum(x.row["frames"] for x in selected),
            selected=0,
            frames=0,
            mbis_role="fit" if split == "common" else "absent",
        )
        items.extend(selected)
    require(
        len({x.key for x in items}) == len(items) == len({x.uid for x in items}),
        "Repeated native scaffold or identifier",
    )
    proof = dict(
        counts=counts,
        prefix=PREFIX,
        drawn_sha256=_fingerprint(items),
        scaffold_index_sha256=registry.INDEX,
        spice_index_sha256=spice.INDEX,
        rosters={name: pin for name, pin in ROSTERS.values()},
        registered_sources={d: meta[d]["source"] for d in SOURCES},
    )
    return items, proof


def _fingerprint(items):
    roster = [[x.domain, x.split, x.key, x.uid] for x in items]
    return hashlib.sha256(encode(roster)).hexdigest()


def _source(runtime, domain, signed):
    """Verify source receipts and sizes without traversing the held-out labels."""
    name, size = SOURCES[domain]
    path = runtime / name
    require(path.stat().st_size == size, f"Unexpected {domain} source size")
    if domain == "spice":
        receipt = path.with_name("source.sha256").read_text().split()
        require(receipt == [signed, path.name], "Changed SPICE source receipt")
    else:
        manifest = read(path.with_name("source.json"))
        require(
            manifest["hdf5"] == path.name
            and manifest["hdf5_bytes"] == size
            and [manifest["hdf5_sha256"], manifest["index_sha256"]] == signed
            and digest(path.with_name("index.csv")) == signed[1],
            "Changed TorsionScan-42 source receipt or index",
        )
    return path


@contextmanager
def _sources(runtime, items, proof):
    with ExitStack() as stack:
        opened = {}
        for domain in dict.fromkeys(x.domain for x in items):
            path = _source(runtime, domain, proof["registered_sources"][domain])
            opened[domain] = stack.enter_context(h5py.File(path, "r"))
        yield opened


def _field(g, name, shape, unit):
    data = g[name]
    require(data.shape == shape and data.attrs["units"] == unit, f"Invalid SPICE {name}")
    return data[:].astype(np.float64, copy=False)


def _coordinates(item, g):
    """Read graph and geometry only. Missing identifiers and units are fatal."""
    row = item.row
    n = row["frames"]
    shape = (n, len(row["z"]), 3)
    mapped, mol = chemistry.prepare(row["smiles"])
    top = mol.topology()
    require(
        mapped == row["smiles"]
        and group_key(mol) == item.key
        and chemistry.numbers(mol) == row["z"]
        and sorted(map(sorted, top.bonds().tolist())) == sorted(map(sorted, row["bonds"])),
        f"Changed MolPy graph {item.uid}",
    )
    if item.domain == "scan":
        axis = row["axis"]
        require(
            g["mapped_isomeric_smiles"].asstr()[()] == mapped
            and np.array_equal(g["atomic_numbers"][:].ravel(), row["z"])
            and np.array_equal(g["torsion_atom_indices"][:], axis)
            and len(g) == n + 4
            and len(set(axis)) == len(axis) == 4
            and all(top.are_bonded(i, j) for i, j in zip(axis, axis[1:], strict=False)),
            "Changed TorsionScan graph, atom order or constraint series",
        )
        x = np.stack([g[f"constraint {j}/coords"][()] for j in range(n)])
        require(x.shape == shape and x.dtype == np.float64, "Invalid TorsionScan coordinates")
        x = mp.op.center_points(x)[0]
    else:
        require(
            g["smiles"].asstr()[0] == mapped
            and g["subset"].asstr()[0].startswith("SPICE PubChem ")
            and np.array_equal(g["atomic_numbers"][:], row["z"]),
            "SPICE graph or atom order changed",
        )
        x = mp.op.center_points(_field(g, "conformations", shape, "bohr"))[0] * BOHR
    require(np.isfinite(x).all(), f"Nonfinite coordinates for {item.uid}")
    return mapped, mol, x


def _check_geometry(mol, x, space):
    chemistry.validate_covalent(
        mol, x, space=space, topology=mol.topology(), radii=mol.covalent_radii()
    )
    angles = nonlinear_angles(mol)
    if angles:
        sine, _ = space.bond_angle_components(x, angles)
        require((sine >= 0.04).all(), "Singular angle")


def _screen(mol, x, space):
    try:
        _check_geometry(mol, x, space)
    except ValueError as failure:
        # The batched MolPy error reports only the first bad frame. Enumerate
        # the remaining failures for the exclusion record, using geometry only.
        bad = []
        for i, frame in enumerate(x):
            try:
                _check_geometry(mol, frame, space)
            except ValueError:
                bad.append(i)
        if not bad:
            raise
        return dict(frame_indices_zero_based=bad, reason=str(failure))
    return None


def select(runtime: Path) -> tuple[list[Item], dict]:
    """Check every nominated geometry, excluding whole graphs without replacement."""
    runtime = Path(runtime)
    drawn, proof = _draw(runtime)
    kept, exclusions = [], []
    space = mp.Box(mp.core.Cell.undefined())
    stream = hashlib.sha256()
    with _sources(runtime, drawn, proof) as sources:
        for item in drawn:
            _, mol, x = _coordinates(item, sources[item.domain][item.uid])
            stream.update(encode([item.uid, item.key, x.shape]))
            stream.update(np.ascontiguousarray(x, dtype="<f8").tobytes())
            reason = _screen(mol, x, space)
            if reason is not None:
                exclusions.append(
                    dict(uid=item.uid, domain=item.domain, split=item.split, **reason)
                )
                continue
            kept.append(item)
            record = proof["counts"][f"{item.domain}/{item.split}"]
            record["selected"] += 1
            record["frames"] += len(x)
    proof.update(
        exclusions=exclusions,
        selection_sha256=_fingerprint(kept),
        drawn_coordinates_sha256=stream.hexdigest(),
    )
    return kept, proof


def _labels(domain, g, x, z):
    n = len(x)
    if domain == "spice":
        energy = _field(g, "dft_total_energy", (n,), "hartree")
        grad = _field(g, "dft_total_gradient", x.shape, "hartree/bohr")
        if "formation_energy" in g:
            form = _field(g, "formation_energy", (n,), "hartree")
            require(np.ptp(energy - form) < 1e-8, "Inconsistent SPICE energy offsets")
        e, f = KCAL * (energy - energy.mean()), (-KCAL / BOHR) * grad
    else:
        # THEMol stores Å, kcal/mol and signed forces in this registered
        # shard. Unlike SPICE, these datasets lack units attributes.
        frames = [g[f"constraint {j}"] for j in range(n)]
        e, f = (np.asarray([r[key][()] for r in frames]) for key in ("energy", "forces"))
        require(
            f.shape == x.shape and e.shape == (n,) and e.dtype == f.dtype == np.float64,
            "Invalid TorsionScan labels",
        )
        e = e - e.mean()
    require(np.isfinite(e).all() and np.isfinite(f).all(), "Nonfinite labels")
    return Labels(z, x, e, f)


def load(runtime: Path, items: list[Item]):
    """Yield (item, mapped, MolPy molecule, Labels) for every unfiltered frame.

    Reconstruct the allowlist before opening labels. The caller may reorder or
    subset the panel, but cannot replace an identity, role or registered row.
    """
    runtime = Path(runtime)
    selected, proof = select(runtime)
    allowed = {x.uid: x for x in selected}
    requested = list(items)
    require(
        all(isinstance(x, Item) and allowed.get(x.uid) == x for x in requested)
        and len({x.uid for x in requested}) == len(requested),
        "Unregistered, altered or repeated pretest record",
    )
    space = mp.Box(mp.core.Cell.undefined())
    with _sources(runtime, requested, proof) as sources:
        for request in requested:
            item = allowed[request.uid]
            group = sources[item.domain][item.uid]
            mapped, mol, x = _coordinates(item, group)
            _check_geometry(mol, x, space)
            yield item, mapped, mol, _labels(item.domain, group, x, item.row["z"])
