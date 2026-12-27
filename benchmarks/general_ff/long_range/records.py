"""Data-only decoder for the paired molecule files in MolLR25.

Never execute a serialized Python object. Inspect literal bytes, tensor sizes,
strides and field names with pickletools. Use only validated contiguous CPU
buffers. No PyG dependency or dynamic import of names found in the file.
"""

from __future__ import annotations

import pickletools
import re
import struct
from pathlib import Path

import lmdb
import numpy as np

SOURCE = "6db16fcef56696b9ee5ca300eeca4e4d40e693cfdc271237473796bbf5fa22db"
ACCEPTANCE = "e0c02aeb31d723fd2cb7de4a6cae858ca30667c4935bae2574b915f203cc5f7d"
PATTERN = re.compile(r"di_molecule_interaction/([a-zA-Z0-9_-]+)/([0-9]+)-([0-9]+)\.lmdb")
SCALAR = {"DoubleStorage": "<f8", "IntStorage": "<i4", "LongStorage": "<i8"}
FIELDS = (
    "pos",
    "atomic_numbers",
    "energy",
    "forces",
    "mol_a",
    "mol_b",
    "distance",
    "order",
    "cluster_ids",
    "cluster_centers",
)


def storage(src, n, kind):
    dt = np.dtype(SCALAR[kind])
    if not 1 <= n <= 8192:
        raise ValueError("Bad tensor size")
    begin = len(src) - dt.itemsize * n
    if (
        begin < 64
        or begin > 400
        or src[begin - 11 : begin - 8] != b"\x01a."
        or struct.unpack_from("<Q", src, begin - 8)[0] != n
        or b"ctorch\n" + kind.encode() + b"\n" not in src[: begin - 8]
        or b"cpu" not in src[: begin - 8]
        or b"little_endian" not in src[: begin - 8]
    ):
        raise ValueError(("Invalid CPU storage", n, kind, begin))
    return np.frombuffer(src, dtype=dt, offset=begin, count=n)


def decode(raw):
    if not raw or len(raw) > 2**20:
        raise ValueError("Invalid frame")
    tensors = {}
    labels = {}
    field = None
    for op, value, _ in pickletools.genops(raw):
        if op.name == "SHORT_BINUNICODE":
            if value in FIELDS:
                field = value
                if value in tensors or value in labels:
                    raise ValueError("Duplicate key")
                if value not in {"mol_a", "mol_b"}:
                    tensors[field] = []
            elif field in {"mol_a", "mol_b"}:
                if not re.fullmatch("[0-9]{1,12}", value) or field in labels:
                    raise ValueError("Invalid PubChem number")
                labels[field] = value
        elif op.name in {"BININT", "BININT1", "BININT2", "BINBYTES", "SHORT_BINBYTES"}:
            tensors[field].append(value)
    if raw[-1:] != b"." or set(labels) | set(tensors) != set(FIELDS):
        raise ValueError("Unknown object layout")
    z = tensors["atomic_numbers"]
    n = z[2]
    if not isinstance(n, int) or not 2 <= n <= 2048:
        raise ValueError("Wrong atom count")
    data = {}
    for name in ("pos", "atomic_numbers", "forces", "energy", "distance", "order"):
        payload, *description = tensors[name]
        if name in ("pos", "forces"):
            if description != [0, n, 3, 3, 1]:
                raise ValueError("Invalid coordinates or strides")
            data[name] = storage(payload, 3 * n, "DoubleStorage").reshape(n, 3)
        elif name == "atomic_numbers":
            if description != [0, n, 1]:
                raise ValueError("Wrong atom list")
            data[name] = storage(payload, n, "IntStorage")
        else:
            if description != [0]:
                raise ValueError("Non-scalar energy, step or distance")
            array = storage(payload, 1, "IntStorage" if name == "order" else "DoubleStorage")
            data[name] = array[0]
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite frame")
    return dict(**labels, **data)


def frames(src: Path):
    with (
        lmdb.open(str(src), readonly=True, subdir=False, lock=False, readahead=False) as env,
        env.begin() as tx,
    ):
        n = tx.stat()["entries"]
        if not 2 <= n <= 512:
            raise ValueError("Frame count")
        rows = [decode(tx.get(str(i).encode())) for i in range(n)]
    names = {(r["mol_a"], r["mol_b"]) for r in rows}
    if len(names) != 1 or any(
        not np.array_equal(r["atomic_numbers"], rows[0]["atomic_numbers"]) for r in rows
    ):
        raise ValueError("Different monomer identities")
    return (
        next(iter(names)),
        rows[0]["atomic_numbers"],
        {
            k: np.stack([r[k] for r in rows])
            for k in ("pos", "forces", "energy", "distance", "order")
        },
    )
