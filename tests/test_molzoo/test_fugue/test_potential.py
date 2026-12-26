"""Fugue: forces, symmetries, parameters once per molecule, padding, compile."""

from __future__ import annotations

import math

import pytest
import torch

from molix.compile import Compiler
from molzoo.fugue import Fugue, FugueTerms


def _energy(model, batch):
    return model.energy(batch.clone())["graphs", "energy"]


class TestFugue:
    def test_forces_are_negative_energy_gradient(self, model, batch):
        out = model(batch.clone())
        live = batch["atoms", "mask"].nonzero()[:6, 0]
        h = 1e-5
        for row in live.tolist():
            for axis in range(3):
                plus, minus = batch.clone(), batch.clone()
                plus["atoms", "pos"][row, axis] += h
                minus["atoms", "pos"][row, axis] -= h
                fd = -(_energy(model, plus).sum() - _energy(model, minus).sum()) / (2 * h)
                assert torch.allclose(out["atoms", "forces"][row, axis], fd, rtol=1e-5, atol=1e-6)

    def test_ghost_atoms_feel_no_force(self, model, batch):
        out = model(batch.clone())
        assert float(out["atoms", "forces"][~batch["atoms", "mask"]].abs().max()) == 0.0

    def test_translation_and_rotation_invariance(self, model, batch):
        e0 = _energy(model, batch)
        angle = 0.7
        R = torch.tensor(
            [
                [math.cos(angle), -math.sin(angle), 0.0],
                [math.sin(angle), math.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        )
        moved = batch.clone()
        moved["atoms", "pos"] = moved["atoms", "pos"] @ R.T + torch.tensor(
            [3.0, -1.0, 2.0], dtype=torch.float64
        )
        assert torch.allclose(_energy(model, moved), e0, atol=1e-9)

    def test_written_bonded_parameters_reprice_the_bonded_energy(self, model, batch):
        out = model.energy(batch.clone())
        topo = out["topology"]
        B = topo["graphs"].batch_size[0]
        K = out["graphs"].batch_size[0] // B

        def spread(value):
            rows = value.shape[0] // B
            shaped = value.reshape(B, 1, rows, *value.shape[1:])
            return shaped.expand(B, K, rows, *value.shape[1:]).reshape(-1, *value.shape[1:])

        t = {ns: topo[ns] for ns in ("bonds", "angles", "propers", "impropers")}
        bonded = (
            model.bond.graph_energy(out, k=spread(t["bonds"]["k"]), r0=spread(t["bonds"]["r0"]))
            + model.angle.graph_energy(
                out, k=spread(t["angles"]["k"]), theta0=spread(t["angles"]["theta0"])
            )
            + model.proper.graph_energy(
                out,
                k=spread(t["propers"]["k"]),
                periodicity=spread(t["propers"]["periodicity"]),
                phase=spread(t["propers"]["phase"]),
            )
            + model.improper.graph_energy(
                out,
                k=spread(t["impropers"]["k"]),
                sign=spread(t["impropers"]["sign"]),
                periodicity=spread(t["impropers"]["periodicity"]),
            )
        )
        nonbonded = out["graphs", "energy_coulomb"] + out["graphs", "energy_lj"]
        assert torch.allclose(bonded + nonbonded, out["graphs", "energy"], rtol=1e-12, atol=1e-9)

    def test_charge_is_conserved(self, model, batch):
        out = model.energy(batch.clone())
        q = out["topology", "atoms", "charge"].view(3, -1).sum(1)
        assert torch.allclose(q, torch.zeros(3, dtype=torch.float64), atol=1e-12)

    def test_same_conformer_same_energy_across_slots(self, model, store):
        molecules = torch.tensor([2])
        local = torch.tensor([[4, 4, 1]])
        b = store.batch(molecules, local, torch.ones((1, 3), dtype=torch.bool))
        e = _energy(model, b)
        assert torch.allclose(e[0], e[1]) and not torch.allclose(e[0], e[2])

    def test_padded_batch_matches_molecule_alone(self, model, store):
        local = torch.tensor([[0, 1, 2], [0, 1, 2]])
        both = store.batch(torch.tensor([0, 2]), local, torch.ones((2, 3), dtype=torch.bool))
        alone = store.batch(torch.tensor([2]), local[:1], torch.ones((1, 3), dtype=torch.bool))
        assert torch.allclose(_energy(model, both)[3:], _energy(model, alone), atol=1e-10)

    def test_atom_permutation_leaves_energy(self, model, conformer_arrays, store):
        """Relabel ethanol's two methyl-like hydrogens: same molecule, same energy."""
        from molix.data.conformer_store import ConformerStore

        arrays = {k: v.copy() for k, v in conformer_arrays.items()}
        n = 9
        perm = list(range(n))
        perm[3], perm[4] = 4, 3  # swap hydrogens 3 and 4 of ethanol (molecule 0)
        inverse = [perm.index(i) for i in range(n)]
        for key in ("numbers", "ring_connectivity", "min_ring_size", "formal_charge"):
            arrays[key][:n] = conformer_arrays[key][:n][perm]
        equi = conformer_arrays["equi_index"][:n]
        arrays["equi_index"][:n] = [inverse[equi[p]] for p in perm]
        for key, ptr in (
            ("bonds", "bond_ptr"),
            ("angles", "angle_ptr"),
            ("propers", "proper_ptr"),
            ("impropers", "improper_ptr"),
        ):
            lo, hi = conformer_arrays[ptr][0], conformer_arrays[ptr][1]
            if hi > lo:
                rows = conformer_arrays[key][lo:hi]
                arrays[key][lo:hi] = [[inverse[a] for a in row] for row in rows]
        c = conformer_arrays["conf_ptr"][1]
        pos = conformer_arrays["positions"][: c * n].reshape(c, n, 3)
        arrays["positions"][: c * n] = pos[:, perm].reshape(-1, 3)
        # equi_index must name each class by its first member in the new order
        first: dict[int, int] = {}
        arrays["equi_index"][:n] = [
            first.setdefault(int(x), k) for k, x in enumerate(arrays["equi_index"][:n])
        ]
        permuted = ConformerStore(
            arrays, store.capacity, conformers=3, device="cpu", dtype=torch.float64
        )
        local = torch.tensor([[0, 1, 2]])
        live = torch.ones((1, 3), dtype=torch.bool)
        e0 = _energy(model, store.batch(torch.tensor([0]), local, live))
        e1 = _energy(model, permuted.batch(torch.tensor([0]), local, live))
        assert torch.allclose(e0, e1, atol=1e-10)

    def test_every_parameter_gets_a_gradient(self, model, batch):
        out = model(batch.clone())
        (out["graphs", "energy"].square().sum() + out["atoms", "forces"].square().sum()).backward()
        missing = [
            n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().max() == 0
        ]
        assert not missing, missing

    @pytest.mark.slow
    def test_compiles_without_graph_breaks(self, small_spec, batch):
        torch.manual_seed(0)
        model = Fugue(small_spec, dtype=torch.float64)
        with torch.no_grad():
            explanation = Compiler.explain(model, batch.clone())
        assert (explanation.graph_count, explanation.graph_break_count) == (1, 0), explanation


class TestFugueLoad:
    def test_round_trip_reproduces_energies(self, model, small_spec, batch, tmp_path):
        path = tmp_path / "fugue.pt"
        torch.save({"spec": small_spec.model_dump(), "model": model.state_dict(), "step": 3}, path)
        loaded = Fugue.load(path, dtype=torch.float64)
        assert torch.equal(_energy(loaded, batch), _energy(model, batch))


BYTEFF_POL = FugueTerms(vdw="exp6", polarization=True, charge_transfer=True)
NONBONDED = ("coulomb", "lj", "repulsion", "dispersion", "polarization", "charge_transfer")


@pytest.fixture
def pair(small_spec) -> tuple[Fugue, Fugue]:
    """One set of weights priced coul-only (``terms=0``) and as ByteFF-Pol (``terms=1``)."""
    spec = small_spec.model_copy(update={"modes": (FugueTerms(), BYTEFF_POL)})
    torch.manual_seed(0)
    coul = Fugue(spec, dtype=torch.float64, terms=0)
    with torch.no_grad():
        for p in coul.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return coul, Fugue(spec, dtype=torch.float64, terms=1, share=coul)


def _bonded(out) -> torch.Tensor:
    graphs = out["graphs"]
    nonbonded = sum(graphs[f"energy_{n}"] for n in NONBONDED if f"energy_{n}" in graphs.keys())
    return graphs["energy"] - nonbonded


class TestFugueModes:
    def test_a_single_mode_model_keeps_the_coul_only_state_dict(self, small_spec):
        keys = Fugue(small_spec, dtype=torch.float64).state_dict().keys()
        assert not [k for k in keys if k.startswith(("polar", "mode_embedding", "repulsion"))]

    def test_shared_models_hold_the_same_tensors(self, pair):
        coul, pol = pair
        a, b = coul.state_dict(), pol.state_dict()
        assert a.keys() == b.keys()
        assert all(a[k].data_ptr() == b[k].data_ptr() for k in a)

    def test_each_mode_prices_its_own_terms_over_shared_bonded_terms(self, pair, batch):
        coul, pol = pair
        out_c, out_p = coul.energy(batch.clone()), pol.energy(batch.clone())
        written_c = {n for n in NONBONDED if f"energy_{n}" in out_c["graphs"].keys()}
        written_p = {n for n in NONBONDED if f"energy_{n}" in out_p["graphs"].keys()}
        assert written_c == {"coulomb", "lj"}
        assert written_p == {
            "coulomb",
            "repulsion",
            "dispersion",
            "polarization",
            "charge_transfer",
        }
        assert torch.allclose(_bonded(out_c), _bonded(out_p), rtol=1e-12, atol=1e-10)
        assert float(out_p["graphs", "energy_polarization"].max()) < 0.0

    def test_the_mode_embedding_moves_the_charges(self, pair, batch):
        coul, pol = pair
        q_c = coul.energy(batch.clone())["topology", "atoms", "charge"]
        q_p = pol.energy(batch.clone())["topology", "atoms", "charge"]
        assert not torch.allclose(q_c, q_p)

    def test_polar_forces_are_negative_energy_gradient(self, pair, batch):
        _, pol = pair
        out = pol(batch.clone())
        h = 1e-5
        for row in batch["atoms", "mask"].nonzero()[:4, 0].tolist():
            plus, minus = batch.clone(), batch.clone()
            plus["atoms", "pos"][row, 0] += h
            minus["atoms", "pos"][row, 0] -= h
            fd = -(_energy(pol, plus).sum() - _energy(pol, minus).sum()) / (2 * h)
            assert torch.allclose(out["atoms", "forces"][row, 0], fd, rtol=1e-5, atol=1e-6)

    def test_every_parameter_is_trained_by_some_mode(self, pair, batch):
        coul, pol = pair
        loss = 0.0
        for model in pair:
            out = model(batch.clone())
            loss = (
                loss
                + out["graphs", "energy"].square().sum()
                + out["atoms", "forces"].square().sum()
            )
        loss.backward()
        missing = [
            n for n, p in coul.named_parameters() if p.grad is None or p.grad.abs().max() == 0
        ]
        assert not missing, missing

    @pytest.mark.slow
    def test_the_polar_mode_compiles_without_graph_breaks(self, pair, batch):
        _, pol = pair
        with torch.no_grad():
            explanation = Compiler.explain(pol, batch.clone())
        assert (explanation.graph_count, explanation.graph_break_count) == (1, 0), explanation
