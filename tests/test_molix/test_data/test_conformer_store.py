"""ConformerStore: per-molecule padding, static batch shapes, conformer slots."""

from __future__ import annotations

import numpy as np
import torch

from molix.data.conformer_store import N_GHOSTS, ConformerStore, StoreCapacity


class TestStoreCapacity:
    def test_covers_largest_molecule_plus_ghosts(self, conformer_arrays):
        cap = StoreCapacity.covering(conformer_arrays)
        assert cap.atoms == 10 + N_GHOSTS
        assert cap.bonds == 10
        assert cap.pairs >= 1


class TestConformerStore:
    def _store(self, arrays, K=4):
        cap = StoreCapacity.covering(arrays)
        return ConformerStore(arrays, cap, conformers=K, device="cpu", dtype=torch.float64), cap

    def test_batch_shapes_are_capacities(self, conformer_arrays):
        store, cap = self._store(conformer_arrays)
        molecules = torch.tensor([0, 2])
        local, live = store.sample_conformers(molecules, torch.Generator().manual_seed(0))
        b = store.batch(molecules, local, live)
        assert b["topology", "atoms"].batch_size[0] == 2 * cap.atoms
        assert b["atoms"].batch_size[0] == 2 * 4 * cap.atoms
        assert b["bonds", "bond_index"].shape == (2, 2 * 4 * cap.bonds)
        assert b["pairs", "pair_index"].shape == (2 * 4 * cap.pairs, 2)
        assert b["graphs"].batch_size[0] == 8

    def test_short_molecule_gets_dead_slots(self, conformer_arrays):
        store, _ = self._store(conformer_arrays, K=4)
        molecules = torch.tensor([1])  # acetamide: 3 conformers
        local, live = store.sample_conformers(molecules, torch.Generator().manual_seed(0))
        assert live.tolist() == [[True, True, True, False]]
        assert sorted(local[0, :3].tolist()) == [0, 1, 2]

    def test_conformers_are_distinct(self, conformer_arrays):
        store, _ = self._store(conformer_arrays, K=4)
        local, live = store.sample_conformers(torch.tensor([2]), torch.Generator().manual_seed(1))
        assert live.all() and len(set(local[0].tolist())) == 4

    def test_conformer_rows_offset_topology_rows(self, conformer_arrays):
        store, cap = self._store(conformer_arrays, K=2)
        molecules = torch.tensor([0, 1])
        local = torch.zeros((2, 2), dtype=torch.long)
        b = store.batch(molecules, local, torch.ones((2, 2), dtype=torch.bool))
        topo = b["topology", "bonds", "bond_index"].view(2, 2, cap.bonds)
        conf = b["bonds", "bond_index"].view(2, 2, 2, cap.bonds)
        for m in range(2):
            local_rows = topo[:, m] - m * cap.atoms
            for k in range(2):
                assert torch.equal(conf[:, m, k] - (m * 2 + k) * cap.atoms, local_rows)

    def test_ghosts_masked_and_dead_terms_nondegenerate(self, conformer_arrays):
        store, cap = self._store(conformer_arrays, K=1)
        b = store.batch(
            torch.tensor([1]),
            torch.zeros((1, 1), dtype=torch.long),
            torch.ones((1, 1), dtype=torch.bool),
        )
        mask = b["atoms", "mask"]
        assert int(mask.sum()) == 9
        angles = b["angles"]
        dead = ~angles["mask"]
        pos = b["atoms", "pos"]
        i, j = angles["atomi"][dead], angles["atomj"][dead]
        assert (pos[i] - pos[j]).norm(dim=-1).min() > 0.5

    def test_labels_kept_apart_from_predictions(self, conformer_arrays):
        store, _ = self._store(conformer_arrays, K=2)
        b = store.batch(
            torch.tensor([0]), torch.tensor([[0, 1]]), torch.ones((1, 2), dtype=torch.bool)
        )
        assert "energy" not in b["graphs"].keys() and "forces" not in b["atoms"].keys()
        assert b["graphs", "energy_ref"].dtype == torch.float64
        assert float(b["graphs", "energy_above_min"].min()) >= 0.0

    def test_further_labels_follow_the_conformer_slots(self, conformer_arrays):
        arrays = dict(conformer_arrays)
        arrays["sapt_es"] = arrays["energy"] * 2.0 + 1.0
        cap = StoreCapacity.covering(arrays)
        store = ConformerStore(
            arrays, cap, conformers=4, device="cpu", dtype=torch.float64, labels=("sapt_es",)
        )
        molecules = torch.tensor([0, 2])
        local, live = store.sample_conformers(molecules, torch.Generator().manual_seed(0))
        b = store.batch(molecules, local, live)
        expected = b["graphs", "energy_ref"] * 2.0 + 1.0
        assert torch.allclose(b["graphs", "sapt_es_ref"], expected)

    def test_atom_labels_follow_the_atom_rows_and_pad_with_nan(self, conformer_arrays):
        arrays = dict(conformer_arrays)
        arrays["prior_q"] = arrays["numbers"].astype(np.float64) * 0.1
        cap = StoreCapacity.covering(arrays)
        store = ConformerStore(
            arrays, cap, conformers=2, device="cpu", dtype=torch.float64, atom_labels=("prior_q",)
        )
        molecules = torch.tensor([2, 0])
        local, live = store.sample_conformers(molecules, torch.Generator().manual_seed(0))
        atoms = store.batch(molecules, local, live)["topology", "atoms"]
        mask = atoms["mask"]
        assert torch.equal(atoms["prior_q"][mask], atoms["Z"][mask].double() * 0.1)
        assert bool(atoms["prior_q"][~mask].isnan().all())
