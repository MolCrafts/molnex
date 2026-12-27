"""Authenticated MBIS tables in MolPy's scaffold namespace.

Only the signed 70,000-row prefix still has historical keys. Its derived
training view omits ambiguous molecules, but this full audit keeps them.
"""

from __future__ import annotations

import csv
from pathlib import Path

import molpy as mp

import chemistry
import scaffold_audit as audit
import scaffold_registry as registry
import shard_census
from census_all import inventory, provenance
from extend_density import NATIVE_CENSUS
from packed import sha
from train import PANEL, SPLIT, read_json

EXPECTED = "927a8fa9cf9b53bfa29c154113d3fb0887ccf2220f15a21bacc266a743b0b8f3"
NOMINATED = 2168896
COUNT = 2168895
TOTAL = 3082151
EXTERNAL = 181
ROLES = {
    "train": "train",
    "reserved": "reserved",
    "quarantine": "quarantine",
    "new_held": "held",
    "known_held": "held",
}
REVISION = "e029fa677b2638b29efa5930a1173d4e41abcab8"


def expected():
    return audit.book(Path(__file__).with_name("native_roles.json"), EXPECTED)


def sign(q):
    return "positive" if q > 0 else "negative" if q < 0 else "neutral"


def catalogue(root, shard, index):
    """Authenticate the graph table, original index and native implementation."""
    if not 0 <= shard < 8:
        raise ValueError("Wrong MBIS shard")
    spec = inventory(root)[shard]
    if spec["shard"] != shard or sha(index) != spec["index_sha256"]:
        raise ValueError(f"Changed MBIS index {shard}")
    if shard == 0:
        folder = root / "extension"
        info = read_json(folder / "census.json")
        producer = dict(
            original=SPLIT,
            panel=PANEL,
            molpy=mp.__version__,
            scaffold_index=registry.INDEX,
            extension=sha(Path(mp._core.__file__)),
            chemistry=sha(Path(chemistry.__file__)),
            code=sha(Path(shard_census.__file__)),
            files=NATIVE_CENSUS,
        )
    else:
        folder = root / "census" / str(shard)
        manifest = read_json(root / "census/manifest.json")
        if manifest["count"] != TOTAL or set(manifest["shards"]) != set(map(str, range(1, 8))):
            raise ValueError("Incomplete MBIS census")
        info = audit.book(folder / "manifest.json", manifest["shards"][str(shard)])
        producer = dict(shard=shard, **provenance(), rejections=sha(folder / "rejected.json"))
    if (
        info.get("rejected") != 0
        or read_json(folder / "rejected.json") != {}
        or info.get("index") != spec["index_sha256"]
        or info.get("files") != expected()["shards"][str(shard)]["table"]
        or any(info.get(key) != val for key, val in producer.items())
        or sha(folder / "census.tsv") != info["files"]
    ):
        raise ValueError(f"Unverified MolPy census {shard}")
    return spec, folder, info


def source(root, shard, folder):
    """Identify an official MBIS shard before reading any label."""
    spec = inventory(root)[shard]
    src = read_json(folder / "source.json")
    if (
        src["revision"] != REVISION
        or src["subset"] != "MBIS"
        or any(
            src[k] != spec[k]
            for k in ("hdf5", "hdf5_sha256", "hdf5_bytes", "index_sha256", "nominations")
        )
    ):
        raise ValueError(f"Wrong MBIS release for shard {shard}")
    return audit.checked(folder / spec["hdf5"], spec["hdf5_sha256"])


def prefix(path):
    reg = registry.registry()
    with audit.checked(path, SPLIT).open() as f:
        for line in f:
            uid, old, held, net, n = line.split()
            group, mask = reg.entry(old)
            original = {"0": registry.FIT, "1": registry.HELD}[held]
            if not mask & original:
                raise ValueError(f"Lost registered role for {uid}")
            tag = ("held" if held == "1" else "train") if mask == original else "quarantine"
            yield uid, group, tag, int(net), int(n), None


def rows(root, shard, folder):
    if shard == 0:
        yield from prefix(root / "split.tsv")
    with (folder / "census.tsv").open() as f:
        for line in f:
            uid, group, tag, net, n, e, *_ = line.split()
            yield uid, group, ROLES[tag], int(net), int(n), int(e)


def joined(root, shard, index, folder):
    """Join in index order. Reading MolPy keys directly avoids a second projection."""
    with index.open() as f:
        for item, row in zip(csv.DictReader(f), rows(root, shard, folder), strict=True):
            uid, group, tag, net, n, e = row
            if uid != item["uuid"] or item["h5_file"] != f"mbis_{shard}.h5":
                raise ValueError(f"MBIS index mismatch at {uid}")
            yield (uid, item["mapped_isomeric_smiles"], group, net, n, e), tag
