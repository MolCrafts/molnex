"""Neighbour-list construction — the owner of the repo Edge Convention.

:class:`NeighborList` builds the cutoff graph (``pair_index`` / ``pair_diff`` /
``pair_dist``) of a collated batch. It is a :class:`~molix.data.task.BatchTask`:
the cutoff graph is a function of positions and a radius, not dataset content,
so it is built on the batch and never stored. It runs before the padder — the
padder, when there is one, is always the last step and owns the static shape —
so the list it writes holds the real pairs only, ``E`` rows.

The search is ``torch.ops.molix.neighbor_pairs`` (``csrc/molix/src/neighbors``):
one native call for the whole batch, every periodic image within the cutoff,
rows source-major in a deterministic order, identical on CPU and CUDA. The op
itself is compile-clean (fixed capacity, no host sync, a Meta kernel); this
module is its eager owner, which reads the pair count once to trim the rows.

:class:`DenseNeighborList` is the padded dense alternative: no list at all.
"""

from __future__ import annotations

import enum
import math

import torch
from tensordict import TensorDict
from torch import nn

from molix import ensure_op_registered
from molix.data.task import BatchTask


class SearchStatus(enum.IntFlag):
    """Bits of the status word ``torch.ops.molix.neighbor_pairs`` returns.

    The op never raises on data — that would need the device to report back
    mid-graph — so everything it cannot honour is a bit in one ``int64``
    tensor, read wherever the caller already synchronises (:class:`NeighborList`
    reads it with the pair count). The values are the ``k*`` constants of
    ``csrc/molix/src/neighbors/pair_search.h``.
    """

    NON_FINITE_POSITION = 1
    #: A fractional coordinate outside int32: the atom is absurdly far from its cell.
    WRAP_OVERFLOW = 2
    #: An accepted pair's cell shift outside int32; the pair is dropped.
    SHIFT_OVERFLOW = 4
    #: More pairs than ``max_pairs``; the first ``max_pairs`` rows are kept.
    CAPACITY = 8
    #: A non-finite cell, or linearly dependent periodic rows; the structure is skipped.
    DEGENERATE_CELL = 16
    #: More than 2**24 periodic images in reach; the structure is skipped.
    IMAGE_LIMIT = 32
    #: ``batch_ptr`` is not ``0 <= ... <= N`` nondecreasing; the segment is skipped.
    BAD_BATCH_PTR = 64


class NeighborList(nn.Module, BatchTask):
    """The cutoff pair list of a collated batch: every image, real pairs only.

    A pair ``(s, t)`` of one graph is listed when
    ``|pos[t] - pos[s] + S @ cell| < cutoff`` (strict) for an integer lattice
    translation ``S``, and is not an atom with itself under ``S = 0``. Under
    ``pbc`` every image is listed — several images of one pair and periodic
    self-images ``(s, s, S != 0)`` included — so a cell shorter than twice the
    cutoff is handled exactly; positions need not be wrapped. Rows are grouped
    by source, in a fixed order; ``pair_diff = pos[t] - pos[s] + S @ cell``
    (the Edge Convention), ``pair_dist = |pair_diff|``.

    Reads ``atoms.pos`` ``(N, 3)``, ``graphs.num_atoms`` ``(B,)`` (atoms of a
    graph contiguous, as collate lays them out; ``atoms.batch`` must agree) and,
    under ``pbc``, ``graphs.cell`` ``(B, 3, 3)`` in Å, rows the lattice vectors.

    Args:
        cutoff: Radius in Å.
        pbc: Periodic along all three cell rows of every graph; ``False`` is an
            open boundary and no cell is read.
        half: One row per pair — ``s < t``, or for a periodic self-image the
            shift whose first nonzero component is negative. ``False`` (the
            default) lists both directions, which every message-passing model
            needs.
        max_pairs: Rows the search is first sized for. Purely a cost hint —
            the output is the same either way: a batch with more pairs is
            searched again at its own size, and the capacity keeps the largest
            count seen. ``None`` sizes it on the first batch.

    Raises:
        ValueError: *cutoff* is not finite and positive, or *max_pairs* is
            negative.
    """

    def __init__(
        self,
        cutoff: float,
        *,
        pbc: bool = False,
        half: bool = False,
        max_pairs: int | None = None,
    ) -> None:
        super().__init__()
        if not (math.isfinite(cutoff) and cutoff > 0):
            raise ValueError(f"cutoff must be finite and positive, got {cutoff}")
        if max_pairs is not None and max_pairs < 0:
            raise ValueError(f"max_pairs must be >= 0, got {max_pairs}")
        ensure_op_registered("neighbor_pairs")
        self.cutoff = float(cutoff)
        self.pbc = bool(pbc)
        self.half = bool(half)
        #: Rows the next search is sized for; grows to the largest pair count seen.
        self.capacity = 0 if max_pairs is None else int(max_pairs)

    @property
    def task_id(self) -> str:
        """Cache-key identity ``nlist:cut=..:pbc=..:half=..``.

        The capacity is not part of it: it never changes the pairs.
        """
        return f"nlist:cut={self.cutoff}:pbc={self.pbc}:half={self.half}"

    def forward(self, frame: TensorDict) -> TensorDict:
        """Search *frame* and replace its ``pairs`` namespace with the real pairs.

        Args:
            frame: A collated batch (see the class docstring for the columns).

        Returns:
            The same *frame*, ``pairs`` holding ``pair_index`` ``(E, 2)``,
            ``pair_diff`` ``(E, 3)`` and ``pair_dist`` ``(E,)``, indices global
            to the batch.

        Raises:
            ValueError: ``atoms.batch`` disagrees with ``graphs.num_atoms``.
            RuntimeError: The search raised any status bit but
                :attr:`SearchStatus.CAPACITY` — a non-finite position, a
                degenerate cell, an image count past the limit.
        """
        pos = frame["atoms", "pos"]
        num_atoms = frame["graphs", "num_atoms"].to(device=pos.device, dtype=torch.long)
        n_graphs = int(frame["graphs"].batch_size[0])
        graph_of_atom = torch.repeat_interleave(
            torch.arange(n_graphs, device=pos.device), num_atoms, output_size=pos.shape[0]
        )
        if "batch" in frame["atoms"].keys() and not torch.equal(
            frame["atoms", "batch"].to(graph_of_atom.dtype), graph_of_atom
        ):
            raise ValueError(
                "atoms.batch disagrees with graphs.num_atoms: the atoms of each graph must be "
                "contiguous and in graph order, as collate lays them out."
            )
        batch_ptr = torch.cat([num_atoms.new_zeros(1), num_atoms.cumsum(0)])
        if self.pbc:
            cell = frame["graphs", "cell"].to(pos.dtype).contiguous()
            periodic = torch.ones(n_graphs, 3, dtype=torch.bool, device=pos.device)
        else:
            cell = pos.new_zeros(n_graphs, 3, 3)
            periodic = torch.zeros(n_graphs, 3, dtype=torch.bool, device=pos.device)
        search = pos.detach().contiguous()
        # Dead rows need an atom to sit on: an atomless batch is searched at zero rows.
        capacity = self.capacity if search.shape[0] else 0

        pair_index, shifts, total, status = torch.ops.molix.neighbor_pairs(
            search, batch_ptr, cell, periodic, self.cutoff, capacity, self.half
        )
        n_pairs, bits = torch.cat([total, status]).tolist()
        if n_pairs > capacity:
            self.capacity = n_pairs
            pair_index, shifts, _, status = torch.ops.molix.neighbor_pairs(
                search, batch_ptr, cell, periodic, self.cutoff, self.capacity, self.half
            )
            bits = int(status[0])
        failed = SearchStatus(bits) & ~SearchStatus.CAPACITY
        if failed:
            raise RuntimeError(f"neighbour search failed on this batch: {failed!r}")

        pair_index = pair_index[:n_pairs]
        source, target = pair_index[:, 0], pair_index[:, 1]
        pair_diff = pos[target] - pos[source]
        if self.pbc:
            lattice = cell[graph_of_atom[source]]
            pair_diff = pair_diff + torch.einsum(
                "ei,eij->ej", shifts[:n_pairs].to(pos.dtype), lattice
            )
        frame["pairs"] = TensorDict(
            {"pair_index": pair_index, "pair_diff": pair_diff, "pair_dist": pair_diff.norm(dim=-1)},
            batch_size=[n_pairs],
        )
        return frame

    def execute(self, data: TensorDict) -> TensorDict:
        """The :class:`~molix.data.task.BatchTask` entry the loader calls: :meth:`forward`."""
        return self(data)


class DenseNeighborList:
    """Pairwise geometry of padded molecules, indices implicit.

    Takes positions as ``(B, N, 3)`` — one row per molecule, padded to a common
    ``N`` — and returns the geometry of every pair as ``(B, N, N, …)``. There is
    no pair *list*: ``(b, i, j)`` **is** the pair, so no index tensor is built,
    transferred, or gathered through.

    **Why dense.** On OMol25 4m the 10 Å cutoff list is 72.5 % of the complete
    per-molecule graph (mean 54.85 atoms/molecule; 3769 list rows against 5200
    complete), so the sparse form pays two ``int64`` indices per pair to skip
    barely a quarter of the work. Measured on the Class-I production batch that
    list is 317 MB of a 344 MB batch (92.2 %), and its gather's backward —
    ``index_put_(accumulate=True)``, 9.9 M atomics into 131 072 atoms — is 48.9 %
    of eager device time. Here the same geometry is a broadcast subtract whose
    backward is a **sum reduction**: no atomics, no indices, no list to ship.

    **Why the cutoff is optional, and why ``None`` is right for a molecule.**
    Truncating a ``1/r`` sum at a radius is a periodic-system technique, where
    the radius bounds the real-space half of an Ewald/PME split. An
    open-boundary molecule has no lattice sum to split: the exact answer is
    every pair, which dense form gives for free. Pass a *cutoff* only for what a
    cutoff is actually for — a short-ranged term (Lennard-Jones), or the
    real-space half of PME.

    Attributes:
        cutoff: Radius in Å, or ``None`` for every pair.
        half: Whether to keep only ``i < j`` (each pair once) rather than both
            orientations.
    """

    def __init__(self, cutoff: float | None = None, *, half: bool = True) -> None:
        """Declare the radius and the orientation convention.

        Args:
            cutoff: Radius in Å. ``None`` keeps every pair — the exact
                open-boundary sum.
            half: Keep ``i < j`` only. ``False`` keeps both orientations, which
                a per-atom (rather than per-pair) accumulation wants.

        Raises:
            ValueError: *cutoff* is given and is not positive.
        """
        if cutoff is not None and cutoff <= 0:
            raise ValueError(f"cutoff must be positive, got {cutoff}")
        self.cutoff = None if cutoff is None else float(cutoff)
        self.half = bool(half)

    def geometry(
        self, pos: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Displacements, distances and the live mask of every pair.

        Shapes are a function of ``pos.shape`` alone, so a compiled region sees
        static shapes and no data-dependent control flow.

        The diagonal is why this is not two lines. ``‖pos_i − pos_i‖`` is zero
        and ``d‖v‖/dv = v/‖v‖`` is **NaN** there, and a NaN gradient on a dead
        row poisons the whole backward even though the forward is finite —
        masking the *output* afterwards does not undo it, because it has already
        flowed into ``pos``. The squared distance is therefore substituted to one
        on every entry that will be masked out, before the square root sees it.

        Args:
            pos: Positions ``(B, N, 3)``.
            mask: Which slots hold a real atom, ``(B, N)``. ``None`` means all.

        Returns:
            ``(diff, dist, live)`` — ``diff`` ``(B, N, N, 3)`` is
            ``pos[:, j] - pos[:, i]`` (source ``i``, target ``j``, the repo Edge
            Convention), ``dist`` ``(B, N, N)``, and ``live`` ``(B, N, N)``
            ``bool``. Dead entries carry a finite ``dist`` of no physical
            meaning: multiply an energy by *live*, never slice by it.

        Raises:
            ValueError: *pos* is not ``(B, N, 3)``, or *mask* does not match it.
        """
        if pos.ndim != 3 or pos.shape[-1] != 3:
            raise ValueError(f"pos must be (B, N, 3), got {tuple(pos.shape)}")
        n = int(pos.shape[1])
        if mask is not None and tuple(mask.shape) != tuple(pos.shape[:2]):
            raise ValueError(
                f"mask must be (B, N) = {tuple(pos.shape[:2])}, got {tuple(mask.shape)}"
            )

        # Edge Convention: pair_diff = pos[target] - pos[source].
        diff = pos.unsqueeze(1) - pos.unsqueeze(2)

        ones = torch.ones((n, n), dtype=torch.bool, device=pos.device)
        live = (
            torch.triu(ones, diagonal=1)
            if self.half
            else ~torch.eye(n, dtype=torch.bool, device=pos.device)
        )
        live = live.expand(pos.shape[0], n, n)
        if mask is not None:
            live = live & mask.unsqueeze(1) & mask.unsqueeze(2)

        square = diff.pow(2).sum(-1)
        dist = torch.where(live, square, torch.ones_like(square)).sqrt()

        if self.cutoff is not None:
            live = live & (dist <= self.cutoff)
        return diff, dist, live
