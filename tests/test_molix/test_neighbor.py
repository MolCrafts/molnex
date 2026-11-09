"""Unit tests for :mod:`molix.neighbor`.

``TestNeighborList`` pins what the module adds on top of the search op — real
rows only, the capacity as a pure cost hint, ``pair_diff`` under the Edge
Convention with the lattice shift folded in, and the refusals.
``TestNeighborPairsOp`` owns which pairs exist (an independent dense reference,
every periodic image, CPU == CUDA); ``TestDenseNeighborList`` the padded dense
alternative.
"""

import re
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from molix.neighbor import DenseNeighborList, NeighborList

#: The two backends of ``torch.ops.molix.get_neighbor_pairs`` (MD's backend until molpy.md).
_KERNELS = Path(__file__).resolve().parents[2] / "csrc/molix/src/neighbors"


def _frame(pos: torch.Tensor, num_atoms: list[int], cell: torch.Tensor | None = None) -> TensorDict:
    """A collated batch of ``len(num_atoms)`` contiguous graphs."""
    counts = torch.tensor(num_atoms)
    graphs: dict = {"num_atoms": counts}
    if cell is not None:
        graphs["cell"] = cell.expand(len(num_atoms), 3, 3)
    membership = torch.repeat_interleave(torch.arange(len(num_atoms)), counts)
    return TensorDict(
        atoms=TensorDict({"pos": pos, "batch": membership}, batch_size=[pos.shape[0]]),
        graphs=TensorDict(graphs, batch_size=[len(num_atoms)]),
        pairs=TensorDict({}, batch_size=[0]),
        batch_size=[],
    )


def test_pair_enumeration_indexes_in_64_bit():
    """The triangular pair index must not be int32 in either backend.

    ``row = floor((sqrt(8*index + 1) + 1) / 2)`` computed in int32 wraps
    negative once ``8*index`` passes 2^31 — from N(N-1)/2 > 2.68e8, i.e. about
    23 200 atoms. On CUDA that was an illegal memory access (found on a
    35 400-atom PEO melt, 6.3e8 candidate pairs); on CPU it silently produced
    wrong rows. A 2.7e8-pair regression test would need tens of GB, so the
    invariant is pinned statically, at the two lines that own it.
    """
    cuda = (_KERNELS / "get_neighbor_pairs.cu").read_text()
    assert re.search(r"const int64_t index = static_cast<int64_t>\(blockIdx\.x\)", cuda)
    assert "int64_t row" in cuda and "int64_t column" in cuda
    assert "sqrtf(8 * index" not in cuda

    cpu = (_KERNELS / "get_neighbor_pairs.cpp").read_text()
    assert "arange(0, num_all_pairs, positions.options().dtype(kInt64))" in cpu
    assert "dtype(kInt32))" not in cpu.split("Tensor neighbors")[0]


class TestNeighborList:
    """``NeighborList``: the batch task over ``torch.ops.molix.neighbor_pairs``."""

    @staticmethod
    def _two_molecules() -> TensorDict:
        pos = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0], [5.0, 5.0, 5.0], [5.0, 5.0, 6.2]],
            dtype=torch.float64,
        )
        return _frame(pos, [3, 2])

    def test_rows_are_the_real_pairs_with_the_edge_convention(self) -> None:
        out = NeighborList(2.0)(self._two_molecules())
        pairs = out["pairs"]
        pos = out["atoms", "pos"]
        source, target = pairs["pair_index"].unbind(1)

        assert pairs.batch_size == (8,)  # 3 + 1 pairs, both directions, no padding
        assert torch.equal(pairs["pair_diff"], pos[target] - pos[source])
        assert torch.equal(pairs["pair_dist"], pairs["pair_diff"].norm(dim=-1))

    @pytest.mark.parametrize("max_pairs", [None, 0, 3, 1000])
    def test_capacity_is_only_a_cost_hint(self, max_pairs) -> None:
        reference = NeighborList(2.0, max_pairs=1000)(self._two_molecules())["pairs"]
        nlist = NeighborList(2.0, max_pairs=max_pairs)
        out = nlist(self._two_molecules())["pairs"]

        assert torch.equal(out["pair_index"], reference["pair_index"])
        assert nlist.capacity == max(8, max_pairs or 0)

    def test_periodic_pair_diff_carries_an_integer_lattice_shift(self) -> None:
        g = torch.Generator().manual_seed(7)
        cell = torch.tensor(
            [[3.0, 0.0, 0.0], [0.6, 2.8, 0.0], [0.3, -0.4, 3.2]], dtype=torch.float64
        )
        pos = torch.rand(5, 3, generator=g, dtype=torch.float64) * 3.0 + 7.0  # unwrapped
        out = NeighborList(4.0, pbc=True)(_frame(pos, [5], cell))["pairs"]
        source, target = out["pair_index"].unbind(1)
        lattice = (out["pair_diff"] - (pos[target] - pos[source])) @ torch.linalg.inv(cell)

        assert torch.allclose(lattice, lattice.round(), atol=1e-9)
        assert bool((out["pair_dist"] < 4.0).all())
        assert bool((source == target).any())  # periodic self-images: the cell is under 2 x 4 Å

    def test_open_boundary_reads_no_cell(self) -> None:
        pos = torch.tensor([[0.1, 0.0, 0.0], [2.9, 0.0, 0.0]], dtype=torch.float64)
        frame = _frame(pos, [2], torch.eye(3, dtype=torch.float64) * 3.0)

        assert NeighborList(1.0)(frame)["pairs"].batch_size == (0,)

    def test_an_atomless_batch_after_a_full_one_has_no_pairs(self) -> None:
        nlist = NeighborList(2.0)
        nlist(self._two_molecules())
        empty = _frame(torch.zeros(0, 3, dtype=torch.float64), [0])

        assert nlist(empty)["pairs"].batch_size == (0,)

    def test_membership_out_of_graph_order_is_refused(self) -> None:
        frame = self._two_molecules()
        frame["atoms", "batch"] = torch.tensor([0, 1, 0, 1, 0])
        with pytest.raises(ValueError, match="contiguous"):
            NeighborList(2.0)(frame)

    def test_a_failed_search_raises(self) -> None:
        frame = self._two_molecules()
        frame["atoms", "pos"][0, 0] = float("nan")
        with pytest.raises(RuntimeError, match="NON_FINITE_POSITION"):
            NeighborList(2.0)(frame)

    def test_task_id_names_the_pairs_not_the_capacity(self) -> None:
        assert NeighborList(5.0, max_pairs=1).task_id == NeighborList(5.0).task_id
        ids = {
            NeighborList(5.0, pbc=p, half=h).task_id for p in (False, True) for h in (False, True)
        }
        assert len(ids) == 4

    def test_execute_is_the_module_call(self) -> None:
        nlist = NeighborList(2.0)
        via_task = nlist.execute(self._two_molecules())["pairs", "pair_index"]

        assert isinstance(nlist, torch.nn.Module)
        assert torch.equal(via_task, nlist(self._two_molecules())["pairs", "pair_index"])


class TestDenseNeighborList:
    """Dense pairwise geometry: ``(b, i, j)`` is the pair, so there is no list.

    The sparse :class:`NeighborList` is the oracle for the geometry itself; what
    these pin is what dense form is *for* — no index tensor, a backward that is a
    reduction rather than a scatter, and a diagonal that does not poison it.
    """

    @staticmethod
    def _two_molecules() -> tuple[torch.Tensor, torch.Tensor]:
        """Two molecules of 3 and 2 atoms, padded to 3."""
        pos = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
                [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [9.0, 9.0, 9.0]],
            ],
            dtype=torch.float64,
        )
        mask = torch.tensor([[True, True, True], [True, True, False]])
        return pos, mask

    def test_half_pairs_are_the_upper_triangle(self) -> None:
        pos, mask = self._two_molecules()
        _diff, _dist, live = DenseNeighborList().geometry(pos, mask)
        assert live[0].sum() == 3  # 3 atoms -> 3 pairs
        assert live[1].sum() == 1  # 2 live atoms -> 1 pair
        assert not live[0].diagonal().any()

    def test_both_orientations_double_the_live_pairs(self) -> None:
        pos, mask = self._two_molecules()
        _d, _r, half = DenseNeighborList(half=True).geometry(pos, mask)
        _d, _r, full = DenseNeighborList(half=False).geometry(pos, mask)
        assert int(full.sum()) == 2 * int(half.sum())

    def test_distance_matches_the_norm_of_the_displacement(self) -> None:
        pos, mask = self._two_molecules()
        diff, dist, live = DenseNeighborList().geometry(pos, mask)
        assert torch.allclose(dist[live], diff[live].norm(dim=-1))

    def test_displacement_follows_the_edge_convention(self) -> None:
        """``pair_diff = pos[target] - pos[source]``; source is the first index."""
        pos, mask = self._two_molecules()
        diff, _dist, _live = DenseNeighborList().geometry(pos, mask)
        assert torch.allclose(diff[0, 0, 1], pos[0, 1] - pos[0, 0])

    def test_padding_is_never_live(self) -> None:
        pos, mask = self._two_molecules()
        _diff, _dist, live = DenseNeighborList().geometry(pos, mask)
        assert not live[1, 2].any() and not live[1, :, 2].any()

    def test_a_cutoff_drops_the_pairs_beyond_it(self) -> None:
        pos, mask = self._two_molecules()
        _d, _r, all_pairs = DenseNeighborList().geometry(pos, mask)
        _d, _r, near = DenseNeighborList(cutoff=1.5).geometry(pos, mask)
        assert int(near.sum()) < int(all_pairs.sum())
        assert bool(near[0, 0, 1])  # r = 1.0
        assert not bool(near[0, 0, 2])  # r = 2.0

    def test_no_cutoff_keeps_every_pair(self) -> None:
        """An open-boundary molecule has no lattice sum to split, so 1/r is exact."""
        pos, mask = self._two_molecules()
        _d, _r, live = DenseNeighborList(cutoff=None).geometry(pos, mask)
        assert int(live[0].sum()) == 3  # the complete graph of 3 atoms

    def test_the_diagonal_does_not_produce_a_nan_gradient(self) -> None:
        """``d‖v‖/dv`` is NaN at ``v = 0`` and the diagonal is always ``v = 0``.

        The forward is finite either way, so only the backward shows it — the
        exact shape of bug that reached production once already (54 NaN
        parameters from ``(0, 0)`` padded rows) and was invisible to a
        forward-only check.
        """
        pos, mask = self._two_molecules()
        pos = pos.clone().requires_grad_(True)
        _diff, dist, live = DenseNeighborList().geometry(pos, mask)
        (dist * live).sum().backward()
        assert pos.grad is not None
        assert torch.isfinite(pos.grad).all()

    def test_zeroed_padding_slots_do_not_produce_a_nan_gradient(self) -> None:
        """Padding is usually all zeros, so every dead pair sits at ``v = 0``.

        A padder leaves the tail of a molecule row zeroed, which makes *every*
        dead entry a coincident pair — the worst case for the substitution, and
        the one a real batch hits on every step.
        """
        pos = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        mask = torch.tensor([[True, True, False, False]])
        _diff, dist, live = DenseNeighborList().geometry(pos, mask)
        (dist * live).sum().backward()
        assert torch.isfinite(pos.grad).all()
        assert torch.equal(pos.grad[0, 2:], torch.zeros(2, 3, dtype=torch.float64))

    def test_two_live_atoms_at_one_point_are_left_undefined(self) -> None:
        """Coincident *live* atoms are degenerate input, not a case to paper over.

        ``d‖v‖/dv = v/‖v‖`` has no value at ``v = 0``, and two atoms at one point
        have no Coulomb energy either. The substitution covers what this class
        controls — the diagonal and the padding it was told about — and does not
        invent a derivative for physics that has none. Pinned so the silence is
        a decision and not an oversight.
        """
        pos = torch.zeros(1, 2, 3, dtype=torch.float64, requires_grad=True)
        _diff, dist, live = DenseNeighborList().geometry(pos)
        (dist * live).sum().backward()
        assert not torch.isfinite(pos.grad).all()

    def test_it_agrees_with_the_sparse_list_on_one_molecule(self) -> None:
        """The sparse half-pair list is the oracle for which pairs exist."""
        pos = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [5.0, 0.0, 0.0]]],
            dtype=torch.float64,
        )
        sparse = NeighborList(3.0, half=True)(_frame(pos[0], [4]))["pairs"]
        pair_index, pair_dist = sparse["pair_index"], sparse["pair_dist"]
        _d, dense_dist, dense_live = DenseNeighborList(cutoff=3.0).geometry(pos)

        want = sorted(
            (min(int(a), int(b)), max(int(a), int(b)), round(float(r), 9))
            for (a, b), r in zip(pair_index, pair_dist, strict=True)
        )
        rows, cols = torch.nonzero(dense_live[0], as_tuple=True)
        got = sorted(
            (int(i), int(j), round(float(dense_dist[0, i, j]), 9))
            for i, j in zip(rows, cols, strict=True)
        )
        assert got == want

    def test_it_refuses_a_flat_position_tensor(self) -> None:
        """``(N, 3)`` is the sparse shape; taking it as ``(B, N)`` would be silent."""
        with pytest.raises(ValueError, match=r"\(B, N, 3\)"):
            DenseNeighborList().geometry(torch.zeros(4, 3))

    def test_it_refuses_a_mask_of_the_wrong_shape(self) -> None:
        with pytest.raises(ValueError, match=r"\(B, N\)"):
            DenseNeighborList().geometry(torch.zeros(2, 3, 3), torch.ones(2, 4, dtype=torch.bool))

    def test_a_non_positive_cutoff_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cutoff"):
            DenseNeighborList(cutoff=0.0)

    @pytest.mark.slow
    def test_it_traces_as_one_graph_with_no_break(self) -> None:
        """A hot-path module compiles whole — CLAUDE.md's iron law.

        Asserts ``graph_count == 1`` alongside the break count: upstream defines
        ``graph_break_count = graph_count - 1``, so a target that never traced
        reports ``-1`` and a bare ``== 0`` check would read a total tracing
        failure as success.
        """
        from molix.compile import Compiler

        nlist = DenseNeighborList(cutoff=3.0)
        pos = torch.randn(2, 5, 3, dtype=torch.float64)
        mask = torch.ones(2, 5, dtype=torch.bool)
        summary = Compiler.explain(nlist.geometry, pos, mask)

        assert summary.graph_count == 1
        assert summary.graph_break_count == 0


# ── torch.ops.molix.neighbor_pairs ─────────────────────────────────────────


def _mixed_batch(dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    """One heterogeneous batch: open molecules, an empty and a one-atom graph,
    a tiny cubic cell under a cutoff longer than the cell (several images,
    periodic self-images), an unwrapped triclinic crystal, a slab with a zero
    inactive row and a wire with nonzero inactive rows.

    Returns ``(positions, batch_ptr, cell, pbc, cutoff)``.
    """
    g = torch.Generator().manual_seed(20261029)
    parts, cells, pbcs = [], [], []

    def add(pos, cell, pbc):
        parts.append(pos)
        cells.append(cell)
        pbcs.append(torch.tensor(pbc))

    zero = torch.zeros(3, 3, dtype=torch.float64)
    add(torch.rand(5, 3, generator=g, dtype=torch.float64) * 4.0, zero, [False] * 3)
    add(torch.zeros(0, 3, dtype=torch.float64), zero, [False] * 3)
    add(torch.rand(1, 3, generator=g, dtype=torch.float64), zero, [False] * 3)
    add(torch.rand(12, 3, generator=g, dtype=torch.float64) * 5.0, zero, [False] * 3)
    cubic = torch.eye(3, dtype=torch.float64) * 2.0
    add(torch.rand(3, 3, generator=g, dtype=torch.float64) @ cubic, cubic, [True] * 3)
    tri = torch.tensor([[4.0, 0.0, 0.0], [1.2, 3.8, 0.0], [0.7, -0.9, 4.1]], dtype=torch.float64)
    frac = torch.rand(8, 3, generator=g, dtype=torch.float64)
    lattice = torch.randint(-3, 4, (8, 3), generator=g).to(torch.float64)
    add((frac + lattice) @ tri, tri, [True] * 3)
    slab = torch.tensor([[3.1, 0.0, 0.0], [0.4, 2.9, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    add(torch.rand(6, 3, generator=g, dtype=torch.float64) * 3.0, slab, [True, True, False])
    wire = torch.tensor([[5.0, 1.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 2.5]], dtype=torch.float64)
    add(torch.rand(4, 3, generator=g, dtype=torch.float64) * 2.5, wire, [False, False, True])

    counts = torch.tensor([len(p) for p in parts])
    ptr = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])
    return (
        torch.cat(parts).to(dtype),
        ptr,
        torch.stack(cells).to(dtype),
        torch.stack(pbcs),
        3.1,
    )


def _reference_keys(pos, ptr, cell, pbc, cutoff, half) -> set[tuple[int, ...]]:
    """Every ``(source, target, Sx, Sy, Sz)`` within the cutoff, by dense enumeration.

    Independent of the kernel's wraps: each ordered atom pair gets a window of
    shifts one wider than the cutoff's reach around ``-round`` of its raw
    fractional separation (``torch.linalg.pinv`` of the active rows). The final
    predicate repeats the kernel's arithmetic in the input dtype —
    ``(pos[t] - pos[s]) + S0 a0 + S1 a1 + S2 a2``, squared and summed left to
    right — so a float32 pair near the cutoff is decided the same way.
    """
    keys: set[tuple[int, ...]] = set()
    rc2 = torch.tensor(cutoff * cutoff, dtype=pos.dtype)
    for b in range(len(ptr) - 1):
        lo, hi = int(ptr[b]), int(ptr[b + 1])
        n = hi - lo
        if n == 0:
            continue
        p = pos[lo:hi]
        active = pbc[b].nonzero().flatten().tolist()
        shifts = torch.zeros(n, n, 1, 3, dtype=torch.long)
        if active:
            dual = torch.linalg.pinv(cell[b, active].double())  # (3, k)
            reach = torch.ceil(cutoff * dual.norm(dim=0)).long() + 1
            frac = p.double() @ dual
            centre = -torch.round(frac[None, :, :] - frac[:, None, :]).long()  # (s, t, k)
            axes = [torch.arange(-int(r), int(r) + 1) for r in reach]
            window = torch.cartesian_prod(*axes).reshape(-1, len(active))
            full = torch.zeros(n, n, len(window), 3, dtype=torch.long)
            full[..., active] = centre[:, :, None, :] + window[None, None]
            shifts = full
        c = cell[b]
        comp = (p[None, :, None, :] - p[:, None, None, :]).expand(n, n, shifts.shape[2], 3)
        comp = comp + shifts[..., 0:1].to(pos.dtype) * c[0]
        comp = comp + shifts[..., 1:2].to(pos.dtype) * c[1]
        comp = comp + shifts[..., 2:3].to(pos.dtype) * c[2]
        d2 = comp[..., 0] * comp[..., 0] + comp[..., 1] * comp[..., 1] + comp[..., 2] * comp[..., 2]
        for s, t, k in (d2 < rc2).nonzero().tolist():
            S = tuple(shifts[s, t, k].tolist())
            if s == t and S == (0, 0, 0):
                continue
            if half and not (s < t or (s == t and next(x for x in S if x != 0) < 0)):
                continue
            keys.add((lo + s, lo + t, *S))
    return keys


def _op_keys(pair_index, shifts, num_pairs) -> list[tuple[int, ...]]:
    n = int(num_pairs[0])
    return [tuple(r) for r in torch.cat([pair_index[:n], shifts[:n].long()], 1).tolist()]


def _search(batch, *, max_pairs=4096, half=False, device="cpu"):
    from molix import ensure_op_registered

    ensure_op_registered("neighbor_pairs")
    pos, ptr, cell, pbc, cutoff = batch
    pos, ptr, cell, pbc = (x.to(device) for x in (pos, ptr, cell, pbc))
    return torch.ops.molix.neighbor_pairs(pos, ptr, cell, pbc, cutoff, max_pairs, half)


class TestNeighborPairsOp:
    """``torch.ops.molix.neighbor_pairs``: the batched, fixed-capacity search."""

    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
    @pytest.mark.parametrize("half", [False, True])
    def test_pairs_match_dense_reference(self, dtype, half) -> None:
        batch = _mixed_batch(dtype)
        pair_index, shifts, num_pairs, status = _search(batch, half=half)

        keys = _op_keys(pair_index, shifts, num_pairs)
        assert int(status[0]) == 0
        assert len(keys) == len(set(keys))
        assert set(keys) == _reference_keys(*batch, half=half)

    def test_half_list_is_one_side_of_each_reverse_pair(self) -> None:
        batch = _mixed_batch(torch.float64)
        full = set(_op_keys(*_search(batch)[:3]))
        half = set(_op_keys(*_search(batch, half=True)[:3]))
        reverse = {(t, s, -x, -y, -z) for s, t, x, y, z in half}

        assert half.isdisjoint(reverse)
        assert half | reverse == full

    def test_rows_are_source_major_with_a_dead_tail(self) -> None:
        batch = _mixed_batch(torch.float64)
        n_atoms, capacity = batch[0].shape[0], 4096
        pair_index, shifts, num_pairs, _ = _search(batch, max_pairs=capacity)
        live = int(num_pairs[0])

        assert torch.all(pair_index[1:live, 0] >= pair_index[: live - 1, 0])
        dead = torch.arange(live, capacity) % n_atoms
        assert torch.equal(pair_index[live:], torch.stack([dead, dead], 1))
        assert not shifts[live:].any()

    def test_overflow_keeps_the_prefix_and_raises_capacity(self) -> None:
        from molix.neighbor import SearchStatus

        batch = _mixed_batch(torch.float64)
        full_index, full_shifts, total, _ = _search(batch)
        keep = int(total[0]) // 2
        pair_index, shifts, num_pairs, status = _search(batch, max_pairs=keep)

        assert SearchStatus(int(status[0])) == SearchStatus.CAPACITY
        assert int(num_pairs[0]) == int(total[0])
        assert torch.equal(pair_index, full_index[:keep])
        assert torch.equal(shifts, full_shifts[:keep])

    @pytest.mark.parametrize(
        ("edit", "flag"),
        [
            ("nan", "NON_FINITE_POSITION"),
            ("parallel_rows", "DEGENERATE_CELL"),
            ("short_ptr", "BAD_BATCH_PTR"),
        ],
    )
    def test_bad_input_raises_its_status_bit(self, edit, flag) -> None:
        from molix.neighbor import SearchStatus

        pos, ptr, cell, pbc, cutoff = _mixed_batch(torch.float64)
        if edit == "nan":
            pos = pos.clone()
            pos[0, 0] = float("nan")
        elif edit == "parallel_rows":
            cell = cell.clone()
            cell[5, 1] = 2.0 * cell[5, 0]
        else:
            ptr = ptr.clone()
            ptr[-1] -= 1
        _, _, _, status = _search((pos, ptr, cell, pbc, cutoff))

        assert SearchStatus(int(status[0])) & SearchStatus[flag]

    def test_meta_shapes_follow_capacity(self) -> None:
        pos, ptr, cell, pbc, cutoff = _mixed_batch(torch.float32)
        pos, ptr, cell, pbc = (x.to("meta") for x in (pos, ptr, cell, pbc))
        out = torch.ops.molix.neighbor_pairs(pos, ptr, cell, pbc, cutoff, 77, False)
        pair_index, shifts, num_pairs, status = out

        assert pair_index.shape == (77, 2) and pair_index.dtype == torch.int64
        assert shifts.shape == (77, 3) and shifts.dtype == torch.int32
        assert num_pairs.shape == status.shape == (1,)

    @pytest.mark.gpu
    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
    @pytest.mark.parametrize("half", [False, True])
    def test_cuda_rows_equal_cpu_rows(self, dtype, half) -> None:
        batch = _mixed_batch(dtype)
        cpu = _search(batch, half=half)
        cuda = _search(batch, half=half, device="cuda")

        for a, b in zip(cpu, cuda, strict=True):
            assert torch.equal(a, b.cpu())

    @pytest.mark.slow
    def test_the_search_and_its_geometry_trace_as_one_graph(self) -> None:
        """The op is the compile seam: Meta shapes from capacity, no host sync.

        Traced together with what a compiled consumer does with its rows — the
        capacity-wide ``pair_diff`` — so a break anywhere between the search and
        the geometry shows up here, not in a model.
        """
        from molix.compile import Compiler

        def search(pos, ptr, cell, pbc):
            pair_index, shifts, num_pairs, status = torch.ops.molix.neighbor_pairs(
                pos, ptr, cell, pbc, 3.1, 512, False
            )
            source, target = pair_index.unbind(1)
            lattice = cell[torch.searchsorted(ptr, source, right=True) - 1]
            shift = torch.einsum("ei,eij->ej", shifts.to(pos.dtype), lattice)
            return pos[target] - pos[source] + shift, num_pairs, status

        pos, ptr, cell, pbc, _ = _mixed_batch(torch.float64)
        summary = Compiler.explain(search, pos, ptr, cell, pbc)

        assert summary.graph_count == 1
        assert summary.graph_break_count == 0
