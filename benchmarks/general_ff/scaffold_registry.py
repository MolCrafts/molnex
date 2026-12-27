"""Resolve signed pre-MolPy scaffold IDs without importing their old producer.

A fresh draw starts from chemistry.group_key. For an indexed MBIS row use the
union of registered roles after projection, including any merged scaffolds.
The read-only index contains SHA-256 pairs and the MBIS roles of each native
scaffold. It contains no molecular coordinates or labels.
"""

from __future__ import annotations

import hashlib
import os
from bisect import bisect_left
from functools import cached_property, lru_cache
from pathlib import Path

from chemistry import group_key, mapped_mol, net_charge, numbers

INDEX = "b64ef33a6a33a2689ccfc7f2dffd03965f72f9166d62a93ee19e0c2d1fc3aea1"
NAME = "scaffold-index.bin"
WIDTH = 65
FIT, HELD, RESERVED = 1, 2, 4
ORIGINAL_VERSION = "2026.09.2"
CENSUS_PROGRAM = "ce0ee2acf62849ad94c92d0099ab2b1c3c9ca2e9cdb9f2353ce298c8ceca9ec9"
SPICE_PROGRAM = "1b9d3e34703d0bbe736cec447c17ce7cde18dd66968a28f4d88e6e99c96aeddb"


def original(record):
    """Provenance of an input already authenticated by its published SHA-256."""
    return record.get("rdkit") == ORIGINAL_VERSION and "molpy" not in record


def original_census(record):
    return original(record) and record.get("code") == CENSUS_PROGRAM


def raw_key(value):
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError("Expected a SHA-256 scaffold identifier")
    token = bytes.fromhex(value)
    if token.hex() != value:
        raise ValueError("Noncanonical scaffold identifier")
    return token


class Registry:
    """Sorted fixed-size records. The verified bytes never change during a run."""

    def __init__(self, path, sha256):
        data = Path(path).read_bytes()
        if not data or len(data) % WIDTH or hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("Wrong scaffold registry")
        self._data = data

    def _key(self, i):
        return self._data[i : i + 32]

    @cached_property
    def roles(self):
        """MBIS provenance by native group, even for a previously unseen molecule."""
        from types import MappingProxyType

        data = self._data
        roles = {}
        for i in range(0, len(data), WIDTH):
            mask = data[i + 64]
            if mask:
                native = data[i + 32 : i + 64]
                if roles.setdefault(native, mask) != mask:
                    raise ValueError("Inconsistent MBIS role mask")
        return MappingProxyType(roles)

    def entry(self, historical):
        token = raw_key(historical)
        offsets = range(0, len(self._data), WIDTH)
        i = bisect_left(offsets, token, key=self._key) * WIDTH
        if self._key(i) != token:
            raise ValueError(f"Unregistered historical scaffold {historical}")
        return self._data[i + 32 : i + 64].hex(), self._data[i + 64]


@lru_cache(maxsize=1)
def _read(path, pin):
    return Registry(path, pin)


def runtime():
    return Path(__file__).resolve().parents[3] / "corpora" / "runtime"


def resource(name):
    store = runtime() / "general-ff-157-20261216T1840Z" / "resources"
    return store / "molpy-20261217-r2" / name


def registry():
    path = Path(os.environ.get("MOLNEX_SCAFFOLD_INDEX", resource(NAME)))
    return _read(path.resolve(), INDEX)


def native(historical):
    """Translate an authenticated source ID. Never hash it a second time."""
    return registry().entry(historical)[0]


def project(keys):
    """Use native keys for exclusion and sampling, even with mixed old panels."""
    source = registry()
    return {source.entry(k)[0] for k in keys}


def partition(group, known, blocked):
    """Assign one re-encoded MBIS scaffold in the authenticated inventory.

    A digest from a different graph encoding cannot be fed back to the
    historical random split. Every input here is already in MolPy space.
    """
    mask = registry().roles.get(raw_key(group))
    if mask is None:
        raise ValueError("Scaffold outside the verified MBIS inventory")
    if mask not in (FIT, HELD, RESERVED):
        return "quarantine"
    if group in blocked or mask == RESERVED:
        return "reserved"
    if mask == FIT:
        return "train"
    return "known_held" if group in known else "new_held"


def allowed(group, role):
    """For fresh samples, exclude groups seen in any incompatible MBIS role."""
    if role not in (FIT, HELD, RESERVED):
        raise ValueError("Expected a single MBIS role")
    mask = registry().roles.get(raw_key(group))
    return mask is None or mask == role


def matches(mol, recorded):
    """Compare a native graph against a current or registered historical key."""
    observed = group_key(mol)
    return observed == recorded or native(recorded) == observed


def separate(historical, role):
    """A new evaluation must exclude every group spanning different MBIS roles."""
    return eligible(historical, role) is not None


def eligible(historical, role):
    """Return the native grouping key only for an unambiguous MBIS role."""
    if role not in (FIT, HELD, RESERVED):
        raise ValueError("Expected a single historical MBIS role")
    key, mask = registry().entry(historical)
    return key if mask == role else None


def verify_row(row):
    """Check map order and all supplied graph invariants of a signed row."""
    mol = mapped_mol(row["smiles"])
    if (
        not matches(mol, row["group"])
        or numbers(mol) != row["z"]
        or "net" in row
        and net_charge(mol) != row["net"]
        or sorted(sorted(pair) for pair in mol.topology().bonds().tolist())
        != sorted(sorted(pair) for pair in row["bonds"])
    ):
        raise ValueError(f"Changed registered molecule {row['uid']}")
    return mol
