"""Unit tests for molrep.encoders.presto.encoder.PrestoEncoder."""

from __future__ import annotations

import pytest
import torch

from molrep.encoders.presto import PrestoEncoder, PrestoEncoderSpec
from tests.conftest import permute_graph
from tests.test_molrep.test_encoders.test_presto.conftest import (
    DTYPE,
    TINY,
    PrototypeReference,
    padded,
)

ATOL = 1e-10


def _encoder(**overrides) -> PrestoEncoder:
    torch.manual_seed(0)
    return PrestoEncoder(PrestoEncoderSpec(**{**TINY, **overrides}), dtype=DTYPE)


class TestPrestoEncoder:
    def test_writes_per_layer_scalar_features(self, molecules):
        out = _encoder()(molecules)
        assert out["atoms", "node_features"].shape == (11, TINY["depth"], TINY["hidden"])

    def test_node_index_follows_the_sorted_table(self):
        index = _encoder().node_index(torch.tensor([8, 1, 7]))
        assert index.tolist() == [3, 0, 2]

    def test_rejects_an_element_outside_the_table(self, molecules):
        molecules["atoms", "Z"][0] = 9
        with pytest.raises(ValueError, match="outside"):
            _encoder()(molecules)

    def test_basis_and_its_slope_vanish_from_the_cutoff_on(self):
        lengths = torch.tensor([3.0, 4.5, 30.0], dtype=DTYPE, requires_grad=True)
        basis = _encoder().radial_features(lengths)
        (slope,) = torch.autograd.grad(basis.sum(), lengths)
        assert not basis.any() and not slope.any()

    def test_permutation_equivariance(self, molecules):
        encoder = _encoder()
        encoder.calibrate(molecules)
        perm = torch.tensor([4, 0, 3, 1, 5, 2, 9, 6, 10, 7, 8])
        ref = encoder(molecules.clone())["atoms", "node_features"]
        got = encoder(permute_graph(molecules, perm))["atoms", "node_features"]
        torch.testing.assert_close(got, ref[perm], atol=ATOL, rtol=0)

    def test_dead_pairs_on_a_real_atom_add_exactly_nothing(self, molecules):
        """A dead row passes through the envelope as an exact zero (spec §6 A1)."""
        encoder = _encoder()
        encoder.calibrate(molecules)
        ref = encoder(molecules.clone())["atoms", "node_features"]
        dead = padded(molecules, cutoff=TINY["r_max"], ghosts=0)
        assert dead["pairs", "pair_index"][-1].tolist() == [0, 0]
        assert torch.equal(encoder(dead)["atoms", "node_features"], ref)

    def test_ghost_atoms_change_no_real_feature(self, molecules):
        encoder = _encoder()
        encoder.calibrate(molecules)
        ref = encoder(molecules.clone())["atoms", "node_features"]
        got = encoder(padded(molecules, cutoff=TINY["r_max"]))["atoms", "node_features"]
        torch.testing.assert_close(got[:11], ref, atol=ATOL, rtol=0)

    def test_calibrate_ignores_ghost_atoms(self, molecules):
        plain, masked = _encoder(), _encoder()
        plain.calibrate(molecules)
        masked.calibrate(padded(molecules, cutoff=TINY["r_max"]))
        for key, value in plain.state_dict().items():
            torch.testing.assert_close(masked.state_dict()[key], value, atol=1e-12, rtol=0)

    def test_calibrate_needs_two_real_atoms(self, molecules):
        batch = padded(molecules, cutoff=TINY["r_max"])
        batch["atoms", "mask"] = torch.zeros(13, dtype=torch.bool)
        with pytest.raises(ValueError, match="two real atoms"):
            _encoder().calibrate(batch)

    @pytest.mark.parametrize("case", ["transfer", "plain"])
    def test_calibration_matches_the_prototype(self, case):
        """Weights from the prototype, statistics from ``calibrate``: equal to the prototype's."""
        reference = PrototypeReference(case)
        fields = reference.spec_fields()
        del fields["scale"]
        encoder = PrestoEncoder(PrestoEncoderSpec(**fields), dtype=DTYPE)
        own = set(encoder.state_dict())
        state = {key: value for key, value in reference.state().items() if key in own}
        statistics = ("moment_scale", "feature_mean", "feature_std")
        weights = {k: v for k, v in state.items() if not k.endswith(statistics)}
        assert encoder.load_state_dict(weights, strict=False).unexpected_keys == []
        encoder.calibrate(reference.batch())
        calibrated = encoder.state_dict()
        assert len(state) == len(calibrated) > len(weights)
        for key, value in state.items():
            torch.testing.assert_close(calibrated[key], value, atol=ATOL, rtol=0)
