"""Disjoint graph batches for the frozen atom encoder and the trainable valence heads.

Every index is local on input. Atom offsets and symmetry-class offsets used by
the encoder differ from the compressed vertex and bond offsets of the heads.
Check the local bounds *before* shifting, so a bad index cannot become a link
to an adjacent molecule.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import molpy as mp
import numpy as np
import torch

from .validation import ELEMENTS, require

# Vertex, bond, angle, proper and improper row layouts in Graph.inputs().
WIDTHS = (537, 2, 13, 3, 3, 7, 3, 5, 8, 6, 4, 1)
KINDS = (0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4)
# Each integer column addresses compressed vertices (0) or distinct bonds (1).
REFERENCES = {1: (0, 0), 4: (0, 1, 1), 7: (0, 0, 1, 1, 1), 10: (0, 1, 1, 1)}
ORDERS = (2, 2, 6, 1)


@dataclass(frozen=True)
class AtomBatch:
    sizes: tuple[int, ...]
    node: torch.Tensor
    edge: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    source: torch.Tensor
    target: torch.Tensor
    degree: torch.Tensor
    equivalent: torch.Tensor
    count: torch.Tensor
    cues: torch.Tensor


def atoms(mols: Sequence, features: Sequence[dict], elements: tuple[int, ...]) -> AtomBatch:
    """Pack the prepared, neutral MolPy graphs without reconstructing their topology."""
    require(len(mols) == len(features) > 0, "Missing encoder features")
    sizes = tuple(m.n_atoms for m in mols)
    bonds = []
    for n, f in zip(sizes, features, strict=True):
        p = f["pairs"]
        require(
            2 <= n <= 80
            and p.ndim == 2
            and p.shape[1] == 2
            and p.dtype.kind in "iu"
            and f["node"].shape == (n, 24)
            and f["edge"].shape == (len(p), 6)
            and f["equivalent"].shape == (n,)
            and f["equivalent"].dtype.kind in "iu"
            and f["formal"].shape == (n,),
            "Invalid atom or edge features",
        )
        bonds.append(len(p))

    def cat(key):
        return np.concatenate([f[key] for f in features])

    node, edge, pairs, ids = map(cat, ("node", "edge", "pairs", "equivalent"))
    require(
        node.dtype == edge.dtype == np.float64
        and np.isfinite(node).all()
        and np.isfinite(edge).all()
        and not np.any(node[:, 12])
        and not np.any(cat("formal")),
        "Expected finite, neutral MolPy features",
    )
    z = np.concatenate([m.atomic_numbers() for m in mols])
    require(
        np.array_equal(np.take(ELEMENTS, node[:, :12].argmax(1)), z)
        and np.all((node[:, :12] == 0) | (node[:, :12] == 1))
        and np.all(node[:, :12].sum(1) == 1)
        and set(z.tolist()) <= set(elements),
        "Inconsistent or unsupported element",
    )
    lengths = np.repeat(sizes, sizes)
    offsets = np.cumsum(sizes) - sizes
    require(
        np.all((ids >= 0) & (ids < lengths))
        and np.all((pairs >= 0) & (pairs < np.repeat(sizes, bonds)[:, None])),
        "Atom reference outside graph",
    )
    pairs = pairs.astype(np.int64, copy=False)
    pairs += np.repeat(offsets, bonds)[:, None]
    ids = ids.astype(np.int64, copy=False)
    ids += np.repeat(offsets, sizes)
    # Use the explicit degree column prepared by MolPy. A second topology
    # construction and two per-molecule tensor conversions would be redundant.
    degree = node[:, 13] * 4
    require(
        np.all(degree > 0) and np.array_equal(np.bincount(pairs.ravel(), minlength=len(z)), degree),
        "Inconsistent degree",
    )
    groups = mp.core.AtomPartition(ids)
    count = groups.counts[groups.indices]
    # For neutral graphs the three total-charge context columns are zero.
    cues = np.zeros((len(z), 4), dtype=np.float64)
    cues[:, 3] = lengths / 32
    left, right = torch.from_numpy(pairs).unbind(1)
    return AtomBatch(
        sizes,
        torch.from_numpy(node),
        torch.from_numpy(edge),
        left,
        right,
        torch.cat((left, right)),
        torch.cat((right, left)),
        torch.from_numpy(degree[:, None]),
        torch.from_numpy(ids),
        torch.from_numpy(count[:, None]),
        torch.from_numpy(cues),
    )


def valence(rows: Sequence, dtype: torch.dtype) -> tuple[tuple[torch.Tensor, ...], np.ndarray]:
    """Concatenate valence inputs by family and return counts for unpacking.

    Integer references are stored as exact small floats in the training
    records. Inference tables already store integers.
    """
    require(len(rows) > 0 and dtype in (torch.float32, torch.float64), "Invalid valence batch")
    require(all(len(r) == len(WIDTHS) for r in rows), "Missing valence inputs")
    sizes = np.asarray([[len(row[k]) for k in (0, 1, 4, 7, 10)] for row in rows], dtype=np.intp)
    require(np.all(sizes[:, :2] > 0), "Missing vertices or bonds")
    offsets = np.cumsum(sizes[:, :2], axis=0) - sizes[:, :2]
    totals = sizes.sum(axis=0)
    inputs = []
    for j, (width, kind) in enumerate(zip(WIDTHS, KINDS, strict=True)):
        arrays = [row[j] for row in rows]
        require(
            all(a.shape == (n, width) for a, n in zip(arrays, sizes[:, kind], strict=True)),
            "Bad valence input shape",
        )
        if j in REFERENCES:
            col = np.concatenate(arrays)
            require(col.dtype.kind in "iuf" and np.isfinite(col).all(), "Invalid graph references")
            integers = col.astype(np.int64, copy=False)
            refs = REFERENCES[j]
            index = np.repeat(np.arange(len(rows)), sizes[:, kind])
            require(
                np.array_equal(col, integers)
                and np.all(integers >= 0)
                and np.all(integers < sizes[:, refs][index]),
                "Non-integral or invalid graph reference",
            )
            integers += offsets[:, refs][index]
            inputs.append(torch.from_numpy(integers))
        else:
            tensor = torch.empty((int(totals[kind]), width), dtype=dtype, device="cpu")
            col = np.concatenate(arrays, out=tensor.numpy(), casting="same_kind")
            require(np.isfinite(col).all(), "Nonfinite valence features")
            inputs.append(tensor)
    return tuple(inputs), sizes[:, 1:]


def single(row, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    """Preserve the one-graph GEMM shapes of the reference implementation."""
    return tuple(
        torch.as_tensor(array, dtype=torch.int64 if j in REFERENCES else dtype, device="cpu")
        for j, array in enumerate(row)
    )


def coefficient_indices(counts: np.ndarray, width: int) -> np.ndarray:
    """Indices into the family-major outputs followed by a zero and a one.

    Training matrices have one constant column directly after each graph's
    last coefficient. Remaining columns are zero padding.
    """
    require(
        counts.ndim == 2
        and counts.shape[1] == len(ORDERS)
        and counts.dtype.kind in "iu"
        and np.all(counts >= 0),
        "Invalid coefficient counts",
    )
    spans = counts.astype(np.int64, copy=False) * ORDERS
    lengths = spans.sum(1)
    require(np.all(lengths < width), "Missing constant column")
    end = int(lengths.sum())
    indices = np.full((len(counts), width), end, dtype=np.int64)
    by_graph = np.cumsum(spans, axis=1) - spans
    by_kind = np.cumsum(spans, axis=0) - spans
    totals = spans.sum(0)
    by_kind += np.cumsum(totals) - totals
    col = np.arange(width)[None, :]
    for kind in range(len(ORDERS)):
        start = by_graph[:, kind, None]
        where = (col >= start) & (col < start + spans[:, kind, None])
        indices[where] = (by_kind[:, kind, None] + col - start)[where]
    indices[np.arange(len(counts)), lengths] = end + 1
    return indices
