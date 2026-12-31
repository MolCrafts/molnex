"""Unit tests for molzoo.presto.potential.PrestoPotential."""

from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict

from molix.compile import Compiler
from molzoo.presto import PrestoPotential, PrestoSpec
from tests.conftest import (
    make_graph_batch,
    permute_graph,
    random_rotation_matrix,
    rotate_graph,
    translate_graph,
)
from tests.test_molzoo.test_presto.conftest import (
    DTYPE,
    TINY,
    PrototypeReference,
    padded,
)

FORCES = ("atoms.pos",)
ATOL = 1e-10


def _model(batch: TensorDict, *, wrt=FORCES, **overrides) -> PrestoPotential:
    """A calibrated model with a non-zero two-body table (it is initialised to zero)."""
    torch.manual_seed(0)
    model = PrestoPotential(PrestoSpec(**{**TINY, **overrides}), wrt=wrt, dtype=DTYPE)
    with torch.no_grad():
        model.pair.normal_(std=0.1)
    model.calibrate(batch)
    return model


def _moved(batch: TensorDict, pos: torch.Tensor) -> TensorDict:
    """``batch`` with its pair geometry rebuilt from ``pos``."""
    return make_graph_batch(
        pos, batch["atoms", "Z"], batch["pairs", "pair_index"], batch["atoms", "batch"]
    )


class TestPrestoPotential:
    def test_writes_energy_atomic_energy_and_forces(self, molecules):
        out = _model(molecules)(molecules)
        assert out["graphs", "energy"].shape == (2,)
        assert out["atoms", "energy"].shape == (11,)
        assert out["atoms", "forces"].shape == (11, 3)
        torch.testing.assert_close(out["atoms", "energy"][:6].sum(), out["graphs", "energy"][0])

    def test_state_dict_is_flat(self, molecules):
        roots = {key.split(".")[0] for key in _model(molecules).state_dict()}
        assert roots == {"embedding", "layers", "norm", "pre", "read", "pair"}

    def test_two_body_table_starts_at_zero(self):
        assert not PrestoPotential(PrestoSpec(**TINY), dtype=DTYPE).pair.any()

    def test_improper_rotation_leaves_energy_and_rotates_forces(self, molecules):
        model = _model(molecules)
        torch.manual_seed(2)
        r = -random_rotation_matrix(dtype=DTYPE)  # det = -1: rotation and reflection at once
        ref = model(molecules.clone())
        got = model(rotate_graph(molecules, r))
        torch.testing.assert_close(
            got["graphs", "energy"], ref["graphs", "energy"], atol=ATOL, rtol=0
        )
        torch.testing.assert_close(
            got["atoms", "forces"], ref["atoms", "forces"] @ r.T, atol=ATOL, rtol=0
        )

    def test_translation_leaves_energy_and_forces(self, molecules):
        model = _model(molecules)
        ref = model(molecules.clone())
        got = model(translate_graph(molecules, torch.tensor([10.0, -3.0, 0.5], dtype=DTYPE)))
        torch.testing.assert_close(
            got["graphs", "energy"], ref["graphs", "energy"], atol=ATOL, rtol=0
        )
        torch.testing.assert_close(
            got["atoms", "forces"], ref["atoms", "forces"], atol=ATOL, rtol=0
        )

    def test_permutation_leaves_energy_and_permutes_forces(self, molecules):
        model = _model(molecules)
        perm = torch.tensor([4, 0, 3, 1, 5, 2, 9, 6, 10, 7, 8])
        ref = model(molecules.clone())
        got = model(permute_graph(molecules, perm))
        torch.testing.assert_close(
            got["graphs", "energy"], ref["graphs", "energy"], atol=ATOL, rtol=0
        )
        torch.testing.assert_close(
            got["atoms", "forces"], ref["atoms", "forces"][perm], atol=ATOL, rtol=0
        )

    def test_a_padded_batch_returns_the_unpadded_energy_and_forces(self, molecules):
        model = _model(molecules)
        ref = model(molecules.clone())
        got = model(padded(molecules, cutoff=TINY["r_max"]))
        torch.testing.assert_close(
            got["graphs", "energy"][:2], ref["graphs", "energy"], atol=ATOL, rtol=0
        )
        torch.testing.assert_close(
            got["atoms", "forces"][:11], ref["atoms", "forces"], atol=ATOL, rtol=0
        )
        assert not got["graphs", "energy"][2].any()  # the sink graph
        assert not got["atoms", "energy"][11:].any() and not got["atoms", "forces"][11:].any()

    def test_forces_match_central_differences(self, molecules):
        forces = _model(molecules)(molecules.clone())["atoms", "forces"]
        model = _model(molecules, wrt=())
        pos = molecules["atoms", "pos"]
        h = 1e-5
        atoms = (0, 3, 8)
        fd = torch.zeros(len(atoms), 3, dtype=pos.dtype)
        with torch.no_grad():
            for row, i in enumerate(atoms):
                for k in range(3):
                    plus, minus = pos.clone(), pos.clone()
                    plus[i, k] += h
                    minus[i, k] -= h
                    fd[row, k] = -(
                        model.energy(_moved(molecules, plus))["graphs", "energy"]
                        - model.energy(_moved(molecules, minus))["graphs", "energy"]
                    ).sum() / (2 * h)
        torch.testing.assert_close(forces[list(atoms)], fd, atol=1e-7, rtol=1e-6)

    def test_net_force_on_each_molecule_is_zero(self, molecules):
        forces = _model(molecules)(molecules)["atoms", "forces"]
        assert forces.abs().max() > 1e-3
        net = torch.stack([forces[:6].sum(0), forces[6:].sum(0)])
        torch.testing.assert_close(net, torch.zeros_like(net), atol=ATOL, rtol=0)

    def test_scale_multiplies_the_network_energy(self, molecules):
        one = _model(molecules, wrt=())(molecules.clone())["graphs", "energy"]
        three = _model(molecules, wrt=(), scale=3.0)(molecules.clone())["graphs", "energy"]
        torch.testing.assert_close(three, 3.0 * one)

    def test_force_loss_reaches_the_parameters(self, molecules):
        model = _model(molecules)
        model(molecules)["atoms", "forces"].pow(2).mean().backward()
        untouched = [
            name
            for name, p in model.named_parameters()
            if p.grad is None or not p.grad.abs().sum() > 0
        ]
        assert untouched == ["read.bias"]  # a constant energy shift moves no force

    @pytest.mark.parametrize("case", ["transfer", "plain"])
    def test_energy_and_forces_match_the_prototype(self, case):
        """The prototype's ``state_dict`` through the key map: same energies and forces."""
        reference = PrototypeReference(case)
        model = PrestoPotential(PrestoSpec(**reference.spec_fields()), wrt=FORCES, dtype=DTYPE)
        model.load_state_dict(reference.state())  # strict: every key mapped, none missing
        out = model(reference.batch())
        torch.testing.assert_close(out["graphs", "energy"][:2], reference.energy, atol=ATOL, rtol=0)
        torch.testing.assert_close(
            out["atoms", "forces"][reference.real], reference.forces, atol=ATOL, rtol=0
        )

    @pytest.mark.slow
    def test_forward_compiles_to_one_graph_in_inference(self, molecules):
        batch = padded(molecules, cutoff=TINY["r_max"])
        model = _model(molecules)
        model(batch.clone())  # spend the eager element gate
        with torch.no_grad():
            explanation = Compiler.explain(model, batch)
        assert (explanation.graph_count, explanation.graph_break_count) == (1, 0), (
            explanation.break_sites
        )
