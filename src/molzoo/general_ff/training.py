"""In-memory training statistics and a differentiable force and energy loss.

For each molecule, append a unit constant to the predicted linear coefficients
to obtain c. The mean squared Cartesian force error is cᵀHc and the relative
energy error is ||Uc||² after dividing U by the square root of the frame count.
Only the inputs, H and U survive construction. Training does not retain a
trajectory, rerun the frozen encoder or differentiate through coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import get_blas_funcs, get_lapack_funcs
from torch import nn

from . import packing, physics, readout
from .validation import require

# Select the built-in wrappers once. The low-level names vary by precision.
dsyrk = get_blas_funcs("syrk", dtype=np.float64)
dtpttr = get_lapack_funcs("tpttr", dtype=np.float64)
stpttr = get_lapack_funcs("tpttr", dtype=np.float32)


@dataclass(frozen=True)
class Sample:
    """One compact record. The upper triangle is packed in row-major order."""

    inputs: tuple[np.ndarray, ...]
    upper: np.ndarray
    energy: np.ndarray
    keep: np.ndarray
    atoms: int


def sample(
    graph, positions, energies, forces, *, dtype=np.float32, max_design_bytes: int = 128 << 20
) -> Sample:
    """Reduce a MolPy graph and labels in Å, kcal/mol and kcal/(mol Å).

    Use double precision for the reduction, including the BLAS symmetric
    rank-k update. The default storage precision matches the research files.
    Budget the Cartesian force design and estimated geometry scratch each
    at 128 MiB or one frame, whichever is larger. The Gram matrix and energy
    rows are separate. Filtering and centering span the entire trajectory.
    """
    x, e, f = (np.asarray(v, dtype=np.float64) for v in (positions, energies, forces))
    require(
        dtype in (np.float32, np.float64)
        and x.ndim == 3
        and len(x)
        and x.shape[1:] == (len(graph.z), 3)
        and f.shape == x.shape
        and e.shape == (len(x),)
        and all(np.isfinite(v).all() for v in (x, e, f)),
        "Invalid training labels",
    )
    require(type(max_design_bytes) is int and max_design_bytes > 0, "Invalid design budget")
    keep = physics.label_quality(x, f)
    require(keep.sum() >= 5, "Too few usable frames")
    if not keep.all():
        x, e, f = x[keep], e[keep], f[keep]
    n = graph.width + 1
    # Let the CPU tensor allocator own the large buffers. NumPy and BLAS use
    # their views directly, without modifying process-wide memory policy.
    # A symmetric molecule can have many more physical paths than there
    # are distinct coefficient rows in the design.
    per_frame = max(x[0].nbytes * n, physics.workspace_bytes_per_frame(graph))
    block = min(len(x), max(1, max_design_bytes // per_frame))
    work = torch.empty((block, *x.shape[1:], n), dtype=torch.float64, device="cpu").numpy()
    gram = torch.empty((n, n), dtype=torch.float64, device="cpu").numpy().T
    energy = torch.empty((len(x), n), dtype=torch.float64, device="cpu").numpy()
    for start in range(0, len(x), block):
        rows = slice(start, start + block)
        design = work[: len(x[rows])]
        energy[rows, :-1], _ = physics.design(graph, x[rows], storage=design)
        nb, fixed = physics.nonbonded(graph, x[rows])
        design[..., -1] = fixed - f[rows]
        energy[rows, -1] = nb.sum(1) - e[rows]
        gram = dsyrk(
            1.0 / x.size,
            design.reshape(-1, n).T,
            c=gram,
            beta=float(start > 0),
            lower=0,
            overwrite_c=1,
        )
    energy -= energy.mean(axis=0, keepdims=True)
    energy = energy.astype(dtype, copy=False)
    upper = gram[~np.tri(n, k=-1, dtype=bool)].astype(dtype, copy=False)
    require(np.isfinite(upper).all() and np.isfinite(energy).all(), "Nonfinite design")
    inputs = tuple(a.astype(dtype, copy=False) for a in graph.inputs())
    return Sample(inputs, upper, energy, keep, len(graph.z))


class Records:
    """Adapter for in-memory samples with the research database's row layout."""

    def __init__(self, samples):
        self.samples = tuple(samples)
        self.rows = []
        for i, s in enumerate(self.samples):
            counts = [len(s.inputs[k]) for k in (0, 1, 4, 7, 10)]
            m, d = s.energy.shape
            self.rows.append((i, 0, *counts, d - 1, m, s.atoms))

    def __getitem__(self, i):
        s = self.samples[i]
        return s.inputs, s.upper, s.energy


def blocks(db, batch: int, ids=None):
    """Group similar widths to limit quadratic padding, preserving order on ties."""
    require(type(batch) is int and batch > 0, "Invalid batch size")
    indices = range(len(db.rows)) if ids is None else ids
    order = sorted(indices, key=lambda i: db.rows[i][7])
    return [order[j : j + batch] for j in range(0, len(order), batch)]


class Batch:
    """Pack records once. Inputs and statistics can be reused across iterations.

    The dtype argument specifies neural input precision. Preserve FP64 label
    statistics even for an FP32 readout. An FP32 model and the historical
    FP32 records retain their original arithmetic and storage.

    The default keeps the original single rectangular tensor layout. Setting
    gram_block_size bounds consecutive groups by their local maximum width.
    Sorting by blocks() first reduces zero padding without splitting a model
    forward or changing the weighting of examples and regularization terms.
    """

    def __init__(self, db, ids, *, dtype=torch.float32, gram_block_size: int | None = None):
        self.ids = tuple(map(int, ids))
        require(self.ids and all(0 <= i < len(db.rows) for i in self.ids), "Invalid batch ids")
        rows = [db.rows[i] for i in self.ids]
        data = [db[i] for i in self.ids]
        self.inputs, counts = packing.valence([record[0] for record in data], dtype)
        lengths = counts @ packing.ORDERS
        require(
            np.array_equal(counts, [r[3:7] for r in rows])
            and np.array_equal(lengths, [r[7] for r in rows])
            and all(r[8] > 0 and r[2] == len(v[0][0]) for r, v in zip(rows, data, strict=True)),
            "Inconsistent graph metadata",
        )
        width = (int(lengths.max()) // 16 + 1) * 16
        frames = max(r[8] for r in rows)
        fp64 = dtype == torch.float64 or any(
            tri.dtype == np.float64 or u.dtype == np.float64 for _, tri, u in data
        )
        precision = torch.float64 if fp64 else torch.float32
        unpack = dtpttr if fp64 else stpttr
        self.molecules = len(rows)
        self.atoms = sum(r[9] for r in rows)
        step = self.molecules if gram_block_size is None else gram_block_size
        require(type(step) is int and step > 0, "Invalid Gram block size")
        groups = []
        energy = torch.zeros((self.molecules, frames, width), dtype=precision, device="cpu")
        z = energy.numpy()
        lower = np.tri(width, dtype=bool)
        for j, (row, (_, tri, u)) in enumerate(zip(rows, data, strict=True)):
            n, m = row[7] + 1, row[8]
            require(
                tri.shape == (n * (n + 1) // 2,)
                and u.shape == (m, n)
                and np.isfinite(tri).all()
                and np.isfinite(u).all(),
                "Invalid training matrices",
            )
            # Row-major upper storage is the LAPACK column-major lower layout.
            # Copy both triangles without assuming a value in LAPACK's unused half.
            a, info = unpack(n, tri, uplo="L")
            require(info == 0, "Cannot unpack Gram matrix")
            if j % step == 0:
                sizes = lengths[j : j + step]
                w = (int(sizes.max()) // 16 + 1) * 16
                groups.append(torch.zeros((len(sizes), w, w), dtype=precision, device="cpu"))
                gram = groups[-1].numpy()
            block = gram[j % step, :n, :n]
            block[:] = a.T
            np.copyto(block, a, where=lower[:n, :n])
            z[j, :m, :n] = u / np.sqrt(m)
        selector = torch.from_numpy(packing.coefficient_indices(counts, width))
        self.stats = (selector, groups[0] if len(groups) == 1 else tuple(groups), energy)
        self.size = sum(
            v.numel() * v.element_size() for v in (*self.inputs, selector, *groups, energy)
        )


def predictions(model, inputs, selector):
    """Gather family-major predictions in each graph's coefficient order."""
    terms, raw = model(*inputs)
    c = readout.vector(terms)
    padded = torch.cat((c, c.new_zeros(1), c.new_ones(1)))
    values = padded.index_select(0, selector.flatten()).view_as(selector)
    regularizer = sum(v.square().sum() / max(1, v.numel()) for v in raw)
    return values, regularizer


def gram_product(gram, v):
    """Multiply the active blocks first. Pad only the resulting vectors."""
    if isinstance(gram, torch.Tensor):
        return torch.bmm(gram, v).squeeze(-1)
    parts = []
    start = 0
    for block in gram:
        end = start + len(block)
        width = block.shape[1]
        y = torch.bmm(block, v[start:end, :width]).squeeze(-1)
        parts.append(torch.nn.functional.pad(y, (0, v.shape[1] - width)))
        start = end
    return torch.cat(parts)


class Loss(nn.Module):
    """Smooth per-graph robust loss, with the R140 hyperparameters as defaults."""

    def __init__(self, model, weight=1.55, penalty=0.04, scale=5.0):
        super().__init__()
        require(
            np.isfinite((weight, penalty, scale)).all()
            and weight >= 0
            and penalty >= 0
            and scale > 0,
            "Invalid loss settings",
        )
        self.model = model
        self.weight = weight
        self.penalty = penalty
        self.scale = scale

    def forward(self, inputs, selector, gram, energy):
        c, reg = predictions(self.model, inputs, selector)
        # Promote only the coefficient vectors for the two residuals. The
        # cast is differentiable and gradients return in the network dtype.
        c = c.to(energy.dtype)
        v = c.unsqueeze(-1)
        force = (gram_product(gram, v) * c).sum(1)
        relative = torch.bmm(energy, v).square().sum((1, 2))
        score = force + self.weight * relative
        robust = ((score + self.scale**2).sqrt() - self.scale).mean()
        return robust + self.penalty * reg, force, relative, reg
