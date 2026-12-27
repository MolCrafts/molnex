"""Monomer identities common to the DES, SPLINTER and third-party validation panels."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry


def digest(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, expected=None):
    if expected and digest(path) != expected:
        raise ValueError("Hash mismatch " + str(path))
    return json.loads(path.read_bytes())


def save(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
    return digest(path)


def hashtext(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def pair(a, b):
    if not a or not b or "\n" in (a + b):
        raise ValueError("Invalid canonical fragment")
    return "\n".join(sorted([a, b]))


def split_key(k, prior):
    if k in prior:
        return "overlap"
    g = int(hashtext("general-ff-25|" + k), 16) % 10
    return "test" if g == 0 else "dev" if g == 1 else "fit"


def key(mol):
    """Canonical monomer identity independent of map, isotope and stereo."""
    return chemistry.canonical_text(mol, stereo=False, isotopes=False)


def explicit(smiles):
    """Read a fragment without folding its drawn hydrogen atoms."""
    return chemistry.read_graph(smiles)


@lru_cache(maxsize=None)
def parse(smiles):
    m = explicit(smiles)
    m = mp.core.AtomMap.from_molecule(m).reorder(m)
    m.clear_atom_property("atom_map")
    # The monomer catalogs include monatomic ions outside the neural domain.
    if any(m.atoms["h_count"]) or any(
        mp.perceive.perceive_implicit_hydrogens(m)
    ):
        raise ValueError("Implicit H " + smiles)
    if m.n_atoms > 1 and any(v != 0 for v in mp.perceive.perceive_valence_deficits(m)):
        raise ValueError("Unresolved valence " + smiles)
    return dict(
        z=chemistry.numbers(m),
        net=chemistry.net_charge(m),
        bonds=m.topology().bonds().tolist(),
        smiles=smiles,
        key=key(m),
        frames={},
    )


@lru_cache(maxsize=16384)
def native_key(text):
    """Canonical MolPy key for an incoming or previously signed monomer label."""
    return key(explicit(text))


def native_pair(text):
    """Compare a stored unordered pair in a single chemical representation."""
    a, b = text.split("\n")
    return pair(native_key(a), native_key(b))


def verify_graph(row):
    """Validate all fields of a signed graph while respecting mapped atom order."""
    current = parse(row["smiles"])
    if (
        set(row) != set(current)
        or any(row[k] != current[k] for k in ("smiles", "z", "net", "frames"))
        or adj(row["bonds"]) != adj(current["bonds"])
        or native_key(row["key"]) != current["key"]
    ):
        raise ValueError("Changed mapped monomer graph")


def register(catalog, smiles):
    item = parse(smiles)
    uid = "u" + hashtext(smiles)[:24]
    if catalog.setdefault(uid, item) != item:
        raise RuntimeError("Identity collision")
    return uid


def adj(pairs):
    return sorted(tuple(sorted((int(i), int(j)))) for i, j in pairs)


def flush(root, name, entries, catalog, data, source):
    rows = sum(q["n"] for q in entries)
    atoms = sum(
        q["n"] * sum(len(catalog[q[t]]["z"]) for t in ("left", "right")) for q in entries
    )
    if data["coords"].shape != (atoms, 3) or any(
        not np.isfinite(v).all() for v in data.values()
    ):
        raise ValueError("Incomplete point data")
    if any(len(v) != rows for k, v in data.items() if k != "coords"):
        raise ValueError("Missing frame")
    loc = root / "records"
    target = loc / (name + ".npz")
    np.savez(target, **data)
    label = save(
        loc / (name + ".json"),
        dict(
            catalog=catalog,
            groups=entries,
            rows=rows,
            atoms=atoms,
            source=source,
            arrays=digest(target),
        ),
    )
    print(name, len(catalog), len(entries), rows, atoms, label, flush=True)
