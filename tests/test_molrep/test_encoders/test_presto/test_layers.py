"""Unit tests for molrep.encoders.presto.layers."""

from __future__ import annotations

import torch

from molrep.encoders.presto.layers import PrestoLayer
from tests.conftest import random_rotation_matrix
from tests.test_molrep.test_encoders.test_presto.conftest import DTYPE

ATOL = 1e-10
N, H, K, P, C, NB = 5, 8, 3, 4, 2, 4
#: Fully connected directed pair list of the 5 atoms.
EDGES = torch.tensor([[i, j] for i in range(N) for j in range(N) if i != j])
#: 6 unique components → full 3×3, and the first occurrence of each back.
FULL = torch.tensor([0, 3, 4, 3, 1, 5, 4, 5, 2])
UNIQUE = torch.tensor([0, 4, 8, 1, 2, 5])


def _layer(*, first: bool = False, last: bool = False, transfer: bool = True) -> PrestoLayer:
    torch.manual_seed(0)
    return PrestoLayer(
        hidden=H,
        channels=K,
        pair_channels=P,
        message_channels=C,
        n_basis=NB,
        first=first,
        last=last,
        transfer=transfer,
        sd_floor=1e-3,
        dtype=DTYPE,
    )


def _geometry(unit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(unit, mono, mono3)`` of unit vectors ``(E, 3)``, written out independently."""
    x, y, z = unit.unbind(-1)
    one = torch.ones_like(x)
    mono = torch.stack([one, x, y, z, x * x, y * y, z * z, x * y, x * z, y * z], -1)
    mono3 = torch.stack(
        [
            x**3,
            y**3,
            z**3,
            x * x * y,
            x * x * z,
            x * y * y,
            y * y * z,
            x * z * z,
            y * z * z,
            x * y * z,
        ],
        -1,
    )
    return unit, mono, mono3


def _inputs() -> tuple[torch.Tensor, ...]:
    """Random ``(h, V, T, basis, unit)`` for the 5-atom graph."""
    generator = torch.Generator().manual_seed(3)
    h = torch.randn(N, H, generator=generator, dtype=DTYPE)
    v = torch.randn(N, C, 3, generator=generator, dtype=DTYPE)
    t = torch.randn(N, C, 6, generator=generator, dtype=DTYPE)
    basis = torch.randn(len(EDGES), NB, generator=generator, dtype=DTYPE)
    unit = torch.nn.functional.normalize(
        torch.randn(len(EDGES), 3, generator=generator, dtype=DTYPE), dim=-1
    )
    return h, v, t, basis, unit


def _rotate_rank2(t: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """``R T Rᵀ`` on the 6 unique components ``(..., 6)``."""
    full = t[..., FULL].reshape(*t.shape[:-1], 3, 3)
    return (r @ full @ r.T).reshape(*t.shape[:-1], 9)[..., UNIQUE]


class TestPrestoLayer:
    def test_output_shapes(self):
        h, v, t, basis, unit = _inputs()
        h1, v1, t1 = _layer()(h, v, t, EDGES, basis, *_geometry(unit))
        assert (h1.shape, v1.shape, t1.shape) == ((N, H), (N, C, 3), (N, C, 6))

    def test_feature_count(self):
        assert _layer().n_features == K + 3 * K * (K + 1) // 2 + K * K

    def test_first_layer_reads_scalars_only_and_has_no_transfer(self):
        layer = _layer(first=True)
        h, _, _, basis, unit = _inputs()
        h1, v1, t1 = layer(h, None, None, EDGES, basis, *_geometry(unit))
        assert not layer.transfer and layer.amp.in_features == C
        assert (h1.shape, v1.shape, t1.shape) == ((N, H), (N, C, 3), (N, C, 6))

    def test_last_layer_returns_no_tensor_state(self):
        layer = _layer(last=True)
        h, v, t, basis, unit = _inputs()
        _, v1, t1 = layer(h, v, t, EDGES, basis, *_geometry(unit))
        assert v1 is None and t1 is None
        assert not {"norm_out", "gate1", "gate2"} & {name for name, _ in layer.named_children()}

    def test_scalars_invariant_and_tensors_covariant_under_improper_rotation(self):
        layer = _layer()
        h, v, t, basis, unit = _inputs()
        torch.manual_seed(2)
        r = -random_rotation_matrix(dtype=DTYPE)  # det = -1: rotation and reflection at once
        h0, v0, t0 = layer(h, v, t, EDGES, basis, *_geometry(unit))
        h1, v1, t1 = layer(h, v @ r.T, _rotate_rank2(t, r), EDGES, basis, *_geometry(unit @ r.T))
        torch.testing.assert_close(h1, h0, atol=ATOL, rtol=0)
        torch.testing.assert_close(v1, v0 @ r.T, atol=ATOL, rtol=0)
        torch.testing.assert_close(t1, _rotate_rank2(t0, r), atol=ATOL, rtol=0)

    def test_tensor_state_norm_is_bounded(self):
        h, v, t, basis, unit = _inputs()
        _, v1, t1 = _layer()(h, v, t, EDGES, 1e3 * basis, *_geometry(unit))
        assert (v1.pow(2).sum((1, 2)) < C).all()
        assert ((t1.pow(2) * torch.tensor([1.0, 1, 1, 2, 2, 2])).sum((1, 2)) < C).all()

    def test_calibrate_standardises_the_invariants_over_the_masked_atoms(self):
        layer = _layer()
        h, v, t, basis, unit = _inputs()
        geometry = _geometry(unit)
        mask = torch.tensor([True, True, True, True, False])
        layer.calibrate(h, v, t, EDGES, basis, *geometry, mask)
        a0, a1, a2, a3 = layer.moments(layer.norm_in(h), v, t, EDGES, basis, *geometry)
        s = layer.moment_scale
        torch.testing.assert_close(s[0], a0[mask].pow(2).mean().sqrt() + 1e-6)
        torch.testing.assert_close(s[1], a1[mask].pow(2).sum(1).mean().sqrt() + 1e-6)
        f = layer.invariants(a0 / s[0], a1 / s[1], a2 / s[2], a3 / s[3])[mask]
        torch.testing.assert_close(layer.feature_mean, f.mean(0))
        torch.testing.assert_close(layer.feature_std, f.std(0) + 1e-3)

    def test_statistics_are_persistent_buffers(self):
        assert {"moment_scale", "feature_mean", "feature_std"} <= set(_layer().state_dict())
