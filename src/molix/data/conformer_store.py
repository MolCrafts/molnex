"""Molecules with all their conformers, resident on one device, batched B molecules × K conformers.

A learnable force field whose parameters are a function of the molecular graph
predicts them once per molecule and prices them at many conformers. The batch
that serves it (spec ``src/molzoo/specs/fugue.md`` §2) holds a ``topology``
namespace — ``B`` molecule slots of ``A`` atom rows each, with the bond graph and
valence lists — and conformer-level ``atoms`` / ``bonds`` / ``angles`` /
``propers`` / ``impropers`` / ``pairs`` / ``graphs`` whose rows are the
topology's repeated for ``K`` conformer slots per molecule.

:class:`ConformerStore` keeps every molecule of a split padded to fixed
per-molecule capacities, on the training device, and assembles a batch with
gathers only: no host work per step and one static shape for every batch.

Padding (the correctness contract of :mod:`molix.data.pad`, per molecule
slot): the last :data:`N_GHOSTS` atom rows of every slot are ghosts (``Z = 1``,
``mask = False``) at fixed, non-degenerate positions; a dead bond joins ghosts
0–1, a dead angle 0–1–2, a dead proper or improper 0–1–2–3, a dead pair is the
self-loop on ghost 0 (never priced: pair styles price ``i < j`` only). A dead
conformer slot — a molecule with fewer than ``K`` conformers — repeats a live
one with ``graphs.mask = False``.

The arrays :class:`ConformerStore` reads are MolHub's
``dataset:molcrafts/fugue-pretrial@1`` / ``fugue-open@1`` split file (CSR arrays; see
``molhub.scripts.build_fugue_pretrial.NPZ_LAYOUT``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from tensordict import TensorDict

__all__ = ["N_GHOSTS", "ConformerStore", "StoreCapacity"]

#: Ghost rows at the end of every molecule slot.
N_GHOSTS = 4
#: Ghost positions, Å: a unit staircase far from any molecule.
_GHOST_POSITIONS = ((100.0, 0.0, 0.0), (101.0, 0.0, 0.0), (101.0, 1.0, 0.0), (101.0, 1.0, 1.0))


@dataclass(frozen=True)
class StoreCapacity:
    """Per-molecule capacities; every store of one run shares one, so every batch has one shape.

    Attributes:
        atoms: Atom rows per molecule slot, ghosts included.
        bonds / angles / propers / impropers / pairs: Rows per molecule slot.
    """

    atoms: int
    bonds: int
    angles: int
    propers: int
    impropers: int
    pairs: int

    @classmethod
    def covering(cls, *arrays: Mapping[str, np.ndarray]) -> StoreCapacity:
        """The smallest capacity that holds every molecule of every split given."""

        def most(key: str) -> int:
            return int(max(np.diff(a[key]).max(initial=0) for a in arrays))

        atoms = most("atom_ptr")
        pairs = 0
        for a in arrays:
            for m in range(len(a["atom_ptr"]) - 1):
                pairs = max(pairs, len(_pairs(a, m)[0]))
        return cls(
            atoms=atoms + N_GHOSTS,
            bonds=most("bond_ptr"),
            angles=max(1, most("angle_ptr")),
            propers=max(1, most("proper_ptr")),
            impropers=max(1, most("improper_ptr")),
            pairs=max(1, pairs),
        )


def _pairs(arrays: Mapping[str, np.ndarray], m: int) -> tuple[np.ndarray, np.ndarray]:
    """Molecule *m*'s nonbonded pairs ``(P, 2)`` (``i < j``, ≥ 3 bonds apart) and relation."""
    a0, a1 = arrays["atom_ptr"][m], arrays["atom_ptr"][m + 1]
    b0, b1 = arrays["bond_ptr"][m], arrays["bond_ptr"][m + 1]
    n = int(a1 - a0)
    adjacency = np.zeros((n, n), dtype=bool)
    bonds = arrays["bonds"][b0:b1]
    adjacency[bonds[:, 0], bonds[:, 1]] = True
    adjacency[bonds[:, 1], bonds[:, 0]] = True
    distance = np.full((n, n), 99, dtype=np.int64)
    np.fill_diagonal(distance, 0)
    reach = np.eye(n, dtype=bool)
    for hops in range(1, 4):
        reach = reach | (reach.astype(np.int64) @ adjacency.astype(np.int64) > 0)
        distance[(distance == 99) & reach] = hops
    i, j = np.triu_indices(n, k=1)
    keep = distance[i, j] >= 3
    relation = np.where(distance[i, j] == 3, 3, 0)[keep]
    return np.stack([i[keep], j[keep]], axis=1), relation


class ConformerStore:
    """One split's molecules, padded per molecule and resident on *device*.

    Args:
        arrays: A MolHub ``fugue-pretrial`` split (``np.load`` of ``<split>.npz``).
        capacity: Per-molecule capacities shared by every store of the run.
        conformers: ``K``, conformer slots per molecule in a batch.
        device: Where every tensor lives.
        dtype: Floating dtype of positions, labels and weights.
        labels: Further per-conformer label arrays of the split (``(n_conf,)``,
            e.g. the SAPT terms of ``fugue-dimer``), each served as
            ``graphs.<name>_ref`` ``(B, K)``; NaN marks a missing label.
        atom_labels: Further per-atom arrays of the split (``(n_atoms,)``, in
            ``atom_ptr`` order, e.g. AM1-BCC charges or GAFF2 ``σ`` / ``ε`` a
            pretraining stage anchors to), each served as ``topology.atoms.<name>``
            ``(B·A,)``; NaN marks a missing label and every padding row.

    Attributes:
        n_molecules: Molecules in the split.
        sources: The split's source names, sorted.
        source: ``(n_molecules,)`` index into :attr:`sources`.
        conformer_count: ``(n_molecules,)`` conformers per molecule.
    """

    def __init__(
        self,
        arrays: Mapping[str, np.ndarray],
        capacity: StoreCapacity,
        *,
        conformers: int,
        device: torch.device | str,
        dtype: torch.dtype,
        labels: tuple[str, ...] = (),
        atom_labels: tuple[str, ...] = (),
    ) -> None:
        self.capacity = capacity
        self.K = int(conformers)
        self.device = torch.device(device)
        self.dtype = dtype
        cap = capacity
        A = cap.atoms
        g = A - N_GHOSTS  # first ghost row
        n_mol = len(arrays["atom_ptr"]) - 1
        self.n_molecules = n_mol
        self.identity = [str(s) for s in arrays["identity"]]
        self.source_names = [str(s) for s in arrays["source"]]

        Z = np.ones((n_mol, A), dtype=np.int64)
        formal = np.zeros((n_mol, A), dtype=np.int64)
        ring_conn = np.zeros((n_mol, A), dtype=np.int64)
        min_ring = np.zeros((n_mol, A), dtype=np.int64)
        equi = np.tile(np.arange(A, dtype=np.int64), (n_mol, 1))
        atom_mask = np.zeros((n_mol, A), dtype=bool)
        bonds = np.tile(np.array([g, g + 1], dtype=np.int64), (n_mol, cap.bonds, 1))
        bond_type = np.zeros((n_mol, cap.bonds), dtype=np.int64)
        in_ring = np.zeros((n_mol, cap.bonds), dtype=np.int64)
        bond_mask = np.zeros((n_mol, cap.bonds), dtype=bool)
        angles = np.tile(np.array([g, g + 1, g + 2]), (n_mol, cap.angles, 1))
        angle_mask = np.zeros((n_mol, cap.angles), dtype=bool)
        propers = np.tile(np.array([g, g + 1, g + 2, g + 3]), (n_mol, cap.propers, 1))
        linear = np.zeros((n_mol, cap.propers), dtype=bool)
        proper_mask = np.zeros((n_mol, cap.propers), dtype=bool)
        impropers = np.tile(np.array([g, g + 1, g + 2, g + 3]), (n_mol, cap.impropers, 1))
        improper_mask = np.zeros((n_mol, cap.impropers), dtype=bool)
        pairs = np.tile(np.array([g, g]), (n_mol, cap.pairs, 1))
        relation = np.zeros((n_mol, cap.pairs), dtype=np.int64)
        n_atoms = np.diff(arrays["atom_ptr"])
        if n_atoms.max(initial=0) > g:
            raise ValueError(f"a molecule has {n_atoms.max()} atoms; the capacity holds {g}")

        conf_count = np.diff(arrays["conf_ptr"])
        n_conf = int(conf_count.sum())
        positions = np.zeros((n_conf, A, 3), dtype=np.float64)
        positions[:, :, 0] = 100.0  # every unused row sits with the ghosts, away from atoms
        positions[:, g:] = np.asarray(_GHOST_POSITIONS)
        forces = np.zeros((n_conf, A, 3), dtype=np.float64)

        def fill(block: np.ndarray, mask: np.ndarray, m: int, key: str, ptr: str) -> None:
            lo, hi = arrays[ptr][m], arrays[ptr][m + 1]
            rows = arrays[key][lo:hi]
            if len(rows) > block.shape[1]:
                raise ValueError(
                    f"molecule {m} has {len(rows)} {key}; the capacity is {block.shape[1]}"
                )
            block[m, : len(rows)] = rows
            mask[m, : len(rows)] = True

        for m in range(n_mol):
            a0, a1 = arrays["atom_ptr"][m], arrays["atom_ptr"][m + 1]
            n = int(a1 - a0)
            Z[m, :n] = arrays["numbers"][a0:a1]
            formal[m, :n] = arrays["formal_charge"][a0:a1]
            ring_conn[m, :n] = arrays["ring_connectivity"][a0:a1]
            min_ring[m, :n] = arrays["min_ring_size"][a0:a1]
            equi[m, :n] = arrays["equi_index"][a0:a1]
            atom_mask[m, :n] = True
            b0, b1 = arrays["bond_ptr"][m], arrays["bond_ptr"][m + 1]
            nb = int(b1 - b0)
            if nb > cap.bonds:
                raise ValueError(f"molecule {m} has {nb} bonds; the capacity is {cap.bonds}")
            bonds[m, :nb] = arrays["bonds"][b0:b1]
            bond_type[m, :nb] = arrays["bond_type"][b0:b1]
            in_ring[m, :nb] = arrays["in_ring"][b0:b1]
            bond_mask[m, :nb] = True
            fill(angles, angle_mask, m, "angles", "angle_ptr")
            fill(propers, proper_mask, m, "propers", "proper_ptr")
            p0, p1 = arrays["proper_ptr"][m], arrays["proper_ptr"][m + 1]
            linear[m, : p1 - p0] = arrays["proper_linear"][p0:p1]
            fill(impropers, improper_mask, m, "impropers", "improper_ptr")
            pair_rows, pair_relation = _pairs(arrays, m)
            if len(pair_rows) > cap.pairs:
                raise ValueError(
                    f"molecule {m} has {len(pair_rows)} pairs; the capacity is {cap.pairs}"
                )
            pairs[m, : len(pair_rows)] = pair_rows
            relation[m, : len(pair_rows)] = pair_relation
            c0, c1 = arrays["conf_ptr"][m], arrays["conf_ptr"][m + 1]
            r0 = arrays["position_ptr"][m]
            block = slice(r0, r0 + (c1 - c0) * n)
            positions[c0:c1, :n] = arrays["positions"][block].reshape(c1 - c0, n, 3)
            forces[c0:c1, :n] = arrays["forces"][block].reshape(c1 - c0, n, 3)

        energy = np.asarray(arrays["energy"], dtype=np.float64)
        conf_ptr = np.asarray(arrays["conf_ptr"], dtype=np.int64)
        minimum = np.asarray([energy[conf_ptr[m] : conf_ptr[m + 1]].min() for m in range(n_mol)])

        def put(x: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
            return torch.as_tensor(x, dtype=dtype).to(self.device)

        f = dtype
        self.Z, self.formal_charge = put(Z), put(formal)
        self.ring_connectivity, self.min_ring_size = put(ring_conn), put(min_ring)
        self.equi_index, self.atom_mask = put(equi), put(atom_mask)
        self.bonds, self.bond_type, self.in_ring = put(bonds), put(bond_type), put(in_ring)
        self.bond_mask = put(bond_mask)
        self.angles, self.angle_mask = put(angles), put(angle_mask)
        self.propers, self.proper_linear, self.proper_mask = (
            put(propers),
            put(linear),
            put(proper_mask),
        )
        self.impropers, self.improper_mask = put(impropers), put(improper_mask)
        self.pairs, self.relation = put(pairs), put(relation)
        self.positions, self.forces = put(positions, f), put(forces, f)
        # Energies stay float64 on the device: relative energies are differences of
        # numbers near 10⁵ kcal/mol, which float32 would round to 10⁻² kcal/mol.
        self.energy = put(energy, torch.float64)
        self.energy_min = put(minimum, torch.float64)
        self.conformer_offset = put(conf_ptr[:-1])
        self.conformer_count = put(conf_count)
        self.n_atoms = put(n_atoms)
        self.sources = tuple(sorted(set(self.source_names)))
        self.source = put(np.asarray([self.sources.index(s) for s in self.source_names]))
        dipole = np.asarray(arrays["dipole"], dtype=np.float64)
        self.dipole = put(dipole, f)
        self.labels = {name: put(np.asarray(arrays[name], dtype=np.float64), f) for name in labels}
        self.atom_labels = {}
        for name in atom_labels:
            padded = np.full((n_mol, A), np.nan, dtype=np.float64)
            values = np.asarray(arrays[name], dtype=np.float64)
            for m in range(n_mol):
                a0, a1 = arrays["atom_ptr"][m], arrays["atom_ptr"][m + 1]
                padded[m, : a1 - a0] = values[a0:a1]
            self.atom_labels[name] = put(padded, f)

    # ------------------------------------------------------------------ batches

    def sample_conformers(
        self, molecules: torch.Tensor, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``K`` distinct conformers per molecule, uniformly; all of them when fewer.

        Args:
            molecules: ``(B,)`` molecule indices on the store's device.
            generator: Random stream on the store's device.

        Returns:
            ``(B, K)`` conformer index within the molecule and ``(B, K)`` live mask.
        """
        count = self.conformer_count[molecules]
        widest = int(self.conformer_count.max())
        score = torch.rand((molecules.shape[0], widest), generator=generator, device=self.device)
        slot = torch.arange(widest, device=self.device)
        score = torch.where(slot[None] < count[:, None], score, score - 2.0)
        local = torch.topk(score, self.K, dim=1).indices
        live = torch.arange(self.K, device=self.device)[None] < count[:, None]
        return torch.where(live, local, local % count[:, None]), live

    def batch(self, molecules: torch.Tensor, local: torch.Tensor, live: torch.Tensor) -> TensorDict:
        """The batch of *molecules* at the conformers *local* (spec ``fugue.md`` §2).

        Args:
            molecules: ``(B,)`` molecule indices.
            local: ``(B, K)`` conformer index within each molecule.
            live: ``(B, K)`` whether each conformer slot is live.

        Returns:
            The nested batch: ``topology`` plus conformer-level namespaces; labels at
            ``graphs.energy_ref`` / ``atoms.forces_ref``.
        """
        cap, K, dev = self.capacity, self.K, self.device
        A = cap.atoms
        B = int(molecules.shape[0])
        slots = torch.arange(B, device=dev)
        atom_offset = (slots * A)[:, None]
        conf_slots = torch.arange(B * K, device=dev).view(B, K)
        conf_offset = (conf_slots * A)[:, :, None]

        def topo_rows(x: torch.Tensor) -> torch.Tensor:
            """``(B, M, w)`` local indices → ``(B·M, w)`` topology rows."""
            return (x[molecules] + atom_offset[:, :, None]).reshape(-1, x.shape[-1])

        def conf_rows(x: torch.Tensor) -> torch.Tensor:
            """``(B, M, w)`` local indices → ``(B·K·M, w)`` conformer rows."""
            local_rows = x[molecules][:, None]  # (B, 1, M, w)
            return (local_rows + conf_offset[:, :, :, None]).reshape(-1, x.shape[-1])

        def flat(x: torch.Tensor) -> torch.Tensor:
            return x[molecules].reshape(-1)

        def conf_flat(x: torch.Tensor) -> torch.Tensor:
            return x[molecules][:, None].expand(B, K, *x.shape[1:]).reshape(-1)

        equi = self.equi_index[molecules] + atom_offset
        topology = TensorDict(
            {
                "atoms": TensorDict(
                    {
                        "Z": flat(self.Z),
                        "formal_charge": flat(self.formal_charge),
                        "ring_connectivity": flat(self.ring_connectivity),
                        "min_ring_size": flat(self.min_ring_size),
                        "equi_index": equi.reshape(-1),
                        "batch": slots.repeat_interleave(A),
                        "mask": flat(self.atom_mask),
                        **{name: flat(value) for name, value in self.atom_labels.items()},
                    },
                    batch_size=[B * A],
                ),
                "bonds": TensorDict(
                    {
                        "bond_index": topo_rows(self.bonds).T.contiguous(),
                        "bond_type": flat(self.bond_type),
                        "in_ring": flat(self.in_ring),
                        "mask": flat(self.bond_mask),
                    },
                    batch_size=[],
                ),
                "angles": _valence(topo_rows(self.angles), flat(self.angle_mask), B * cap.angles),
                "propers": _valence(
                    topo_rows(self.propers),
                    flat(self.proper_mask),
                    B * cap.propers,
                    linear=flat(self.proper_linear),
                ),
                "impropers": _valence(
                    topo_rows(self.impropers), flat(self.improper_mask), B * cap.impropers
                ),
                "graphs": TensorDict(
                    {
                        "mask": torch.ones(B, dtype=torch.bool, device=dev),
                        "source": self.source[molecules],
                    },
                    batch_size=[B],
                ),
            },
            batch_size=[],
        )
        index = self.conformer_offset[molecules][:, None] + local  # (B, K)
        energy = self.energy[index]
        frame = TensorDict(
            {
                "topology": topology,
                "atoms": TensorDict(
                    {
                        "pos": self.positions[index].reshape(B * K * A, 3),
                        "forces_ref": self.forces[index].reshape(B * K * A, 3),
                        "batch": conf_slots.reshape(-1).repeat_interleave(A),
                        "mask": conf_flat(self.atom_mask) & live.reshape(-1).repeat_interleave(A),
                    },
                    batch_size=[B * K * A],
                ),
                "bonds": TensorDict(
                    {
                        "bond_index": conf_rows(self.bonds).T.contiguous(),
                        "mask": conf_flat(self.bond_mask),
                    },
                    batch_size=[],
                ),
                "angles": _valence(
                    conf_rows(self.angles), conf_flat(self.angle_mask), B * K * cap.angles
                ),
                "propers": _valence(
                    conf_rows(self.propers), conf_flat(self.proper_mask), B * K * cap.propers
                ),
                "impropers": _valence(
                    conf_rows(self.impropers), conf_flat(self.improper_mask), B * K * cap.impropers
                ),
                "pairs": TensorDict(
                    {
                        "pair_index": conf_rows(self.pairs),
                        "relation": conf_flat(self.relation),
                    },
                    batch_size=[B * K * cap.pairs],
                ),
                "graphs": TensorDict(
                    {
                        "energy_ref": energy,
                        "energy_above_min": (energy - self.energy_min[molecules][:, None]).to(
                            self.dtype
                        ),
                        "mask": live,
                        "molecule": slots[:, None].expand(B, K),
                        "dipole_ref": self.dipole[index],
                        **{f"{name}_ref": value[index] for name, value in self.labels.items()},
                    },
                    batch_size=[B, K],
                ),
            },
            batch_size=[],
        )
        frame["graphs"] = frame["graphs"].reshape(B * K)
        return frame


def _valence(
    rows: torch.Tensor, mask: torch.Tensor, n: int, *, linear: torch.Tensor | None = None
) -> TensorDict:
    """A valence namespace from ``(n, w)`` index rows."""
    columns = {
        name: rows[:, c]
        for c, name in enumerate(("atomi", "atomj", "atomk", "atoml")[: rows.shape[1]])
    }
    columns["mask"] = mask
    if linear is not None:
        columns["linear"] = linear
    return TensorDict(columns, batch_size=[n])
