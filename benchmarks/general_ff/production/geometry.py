"""Reproducible geometry screening for the production training index.

This stage never changes the charge admission decision or the monitor set.
Local atom rows in the evidence are zero-based, in atom-map order.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import molpy as mp
import numpy as np

from packed import sha
from train import read_json

LIMITS = (0.4, 4.0)


def hash_array(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def mask_geometry(sizes, x, pairs):
    """Measure packed molecules in Å, omitting only the loader's terminal zeros."""
    sizes, x, pairs = np.asarray(sizes), np.asarray(x), np.asarray(pairs)
    if (
        sizes.ndim != 2
        or sizes.shape[1] != 2
        or len(sizes) == 0
        or sizes.dtype.kind not in "iu"
        or pairs.dtype.kind not in "iu"
        or x.dtype.kind not in "fiu"
        or x.ndim != 2
        or pairs.ndim != 2
    ):
        raise ValueError("Invalid packed geometry")
    n, m = sizes.sum(0, dtype=np.int64)
    if (int(n), int(m)) == (len(x) - 1, len(pairs) - 1):
        if np.any(x[-1]) or np.any(pairs[-1]):
            raise ValueError("Invalid terminal padding")
        x, pairs = x[:-1], pairs[:-1]
    extent = mp.Box(mp.core.Cell.undefined()).bond_length_bounds(
        np.asarray(x, dtype=float),
        np.asarray(pairs, dtype=np.int64),
        np.asarray(sizes, dtype=np.int64),
    )
    return (extent[:, 0] < LIMITS[0]) | (extent[:, 1] > LIMITS[1]), extent


def uid_hash(uids):
    """Bind the ordered UUIDs in the same encoding as the source partitions."""
    return hashlib.sha256(("\n".join(uids) + "\n").encode()).hexdigest()


def _screen(fields, uids, info):
    train, held, sizes = (fields[k] for k in ("train", "held", "sizes"))
    n = len(sizes)
    if any(a.ndim != 1 or a.dtype.kind not in "iu" for a in (train, held)) or not np.array_equal(
        np.sort(np.concatenate((train, held))), np.arange(n)
    ):
        raise ValueError("Expected a complete disjoint training and monitor split")
    x, pairs, z, net = (fields[k] for k in ("x", "pairs", "z", "net"))
    flagged, bounds = mask_geometry(sizes, x, pairs)
    offsets = np.vstack((np.zeros(2, dtype=np.int64), sizes.cumsum(axis=0, dtype=np.int64)))
    if (
        net.shape != (n + 1,)
        or z.shape != (len(x),)
        or len(x) != offsets[-1, 0] + 1
        or any(a.dtype.kind not in "iu" or a[-1] != 0 for a in (net, z))
    ):
        raise ValueError("Invalid resident atom or charge rows")
    excluded = train[flagged[train]]
    active = train[~flagged[train]]
    monitor = held[flagged[held]]
    monitor_ids = set(monitor.tolist())
    quarantine = []
    space = mp.Box(mp.core.Cell.undefined())
    for idx in np.flatnonzero(flagged).tolist():
        a, e = offsets[idx]
        b, f = offsets[idx + 1]
        local = pairs[e:f]
        d = space.bond_lengths(x[a:b], local)
        if not np.array_equal(bounds[idx], [d.min(), d.max()]):
            raise ValueError("Inconsistent local bond lengths")
        bonds = [
            dict(rows=row.tolist(), numbers=z[a:b][row].tolist(), length=float(length))
            for row, length in zip(local, d, strict=True)
            if length < LIMITS[0] or length > LIMITS[1]
        ]
        if not bonds:
            raise ValueError("Missing offending bond")
        try:
            uid = uids[idx]
        except (IndexError, KeyError) as exc:
            raise ValueError("Missing geometry identity") from exc
        quarantine.append(
            dict(
                index=idx,
                uid=uid,
                split="monitor" if idx in monitor_ids else "training",
                charge=int(net[idx]),
                atoms_bonds=sizes[idx].tolist(),
                bounds=bounds[idx].tolist(),
                bonds=bonds,
            )
        )
    report = dict(
        training=info["training"],
        uid_sha=info["uid_sha"],
        source=sha(Path(__file__)),
        extension=sha(Path(mp._core.__file__)),
        scope="production training only",
        limits_angstrom=list(LIMITS),
        atom_rows="zero-based in atom-map order",
        sizes=hash_array(sizes),
        train=hash_array(train),
        held=hash_array(held),
        active=hash_array(active),
        nominated=len(train),
        train_count=len(active),
        held_count=len(held),
        excluded=excluded.tolist(),
        flagged_monitor=monitor.tolist(),
        atoms_bonds=sizes[active].sum(0).tolist(),
        charge_counts={
            str(k): int(v) for k, v in zip(*np.unique(net[active], return_counts=True), strict=True)
        },
        bounds_angstrom=[float(bounds[:, 0].min()), float(bounds[:, 1].max())],
        quarantine=quarantine,
    )
    return active, report


def prepare(fields, uids, info):
    """Keep identities only for flagged rows after checking the full ordering."""
    if len(uids) != len(fields["sizes"]) or uid_hash(uids) != info["uid_sha"]:
        raise ValueError("Unexpected order of molecular identities")
    return _screen(fields, uids, info)[1]


def replay(fields, folder, info):
    """Recheck every length and return a new index, preserving the source order."""
    path = folder / "geometry.json"
    if sha(path) != info["geometry"]:
        raise ValueError("Changed geometry receipt")
    record = read_json(path)
    uids = {r["index"]: r["uid"] for r in record["quarantine"]}
    active, current = _screen(fields, uids, info)
    if current != record:
        raise ValueError("Geometry screening did not reproduce the sealed index")
    return active
