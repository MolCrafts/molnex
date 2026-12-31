"""Exercise compact motion coefficients without a model checkpoint or a neural runtime."""

from __future__ import annotations

from copy import deepcopy

import molpy as mp
import numpy as np
import pytest

from molzoo.general_ff import chemistry
from molzoo.general_ff.electrostatics.response import Response, validate


def graph(smiles):
    _, mol = chemistry.prepare(smiles)
    z = mol.atomic_numbers()
    features = chemistry.features(mol, ring_basis="minimum")
    frames = mp.ff.charge.MultipoleFrames.from_topology(
        mol.topology(),
        z,
        features["equivalent"],
        linear=features["node"][:, 21].astype(bool),
        planar=features["node"][:, 22].astype(bool),
    )
    row = dict(z=z.tolist(), bonds=features["pairs"].tolist())
    return mol, row, Response(mol, features, frames.recipes)


def weights(width, arm):
    sites = np.zeros((7, 58))
    active = 4 if arm == "local" else 7
    sites[:active, 0] = np.arange(1, active + 1)
    sites[:active, 25] = -0.2
    sites[:active, 26] = 1.0
    w = dict(
        center=np.zeros(width),
        pcs=np.zeros((width, 32)),
        length=np.zeros(396),
        cosine=np.zeros(532),
    )
    w["pcs"][0, 0] = 0.25
    w[arm] = sites.ravel()
    # Sum, absolute difference and product appear in separate endpoint blocks.
    w["length"][[0, 58 + 25, 116 + 26]] = [0.65, 0.10, 0.20]
    w["cosine"][[0, 25, 58 + 25, 116 + 25]] = [-0.3, 0.5, 0.1, 0.2]
    return w


@pytest.mark.parametrize("smi", ["[H][H]", "O", "CC(=O)O", "c1ccccc1"])
def test_export_uses_molpy_paths_and_current_state_and_weights(smi):
    mol, row, model = graph(smi)
    n = mol.n_atoms
    q = np.linspace(-0.1, 0.1, n)
    h = np.linspace(0.3, 0.1, n)
    i, j = np.asarray(row["bonds"]).T
    triples = sorted((int(c), int(a), int(b)) for a, c, b in mol.topology().angles())
    # Reuse one prepared graph across rank, hidden width, and independent weights.
    for rank, start, width, arm in ((1, 3, 256, "all"), (2, 6, 512, "local"), (2, 6, 256, "all")):
        w = weights(width, arm)
        y = np.zeros((n, start + width))
        y[:, 0], y[:, start] = q, h
        y[:, 1:start] = 9.0
        result = model.export(y, rank, w, arm)
        validate(row, result, arm)
        expected = (np.arange(1, 8) + h[:, None] - 0.2 * q[:, None]) * [
            0.5,
            0.25,
            0.15,
            0.5,
            1.5,
            1.5,
            0.02,
        ]
        if arm == "local":
            expected[:, 4:] = 0
        np.testing.assert_allclose(result["sites"], expected, atol=1e-14)
        np.testing.assert_allclose(
            result["lengths"], 1.3 + 0.1 * abs(q[i] - q[j]) + 0.2 * h[i] * h[j]
        )
        np.testing.assert_allclose(
            result["cosines"],
            [
                -0.3 + 0.5 * q[c] + 0.1 * (q[a] + q[b]) + 0.2 * abs(q[a] - q[b])
                for c, a, b in triples
            ],
        )
        y[:, 1:start] = -100
        assert model.export(y, rank, w, arm) == result
        w["length"][0] = 10
        w["cosine"][0] = -10
        w["center"][0] = 1.0
        other = model.export(y, rank, w, arm)
        assert other["lengths"] == [2.85] * len(i)
        assert other["cosines"] == [-1.0] * len(triples)
        assert other["sites"] != result["sites"]


def test_response_rejects_missing_or_disabled_channels_and_invalid_references():
    _, row, model = graph("O")
    w = weights(256, "local")
    y = np.zeros((3, 259))
    value = model.export(y, 1, w, "local")
    for name, bad in (
        ("sites", np.full((3, 7), 101.0)),
        ("lengths", [0.799, 1.0]),
        ("lengths", [1.0, 2.851]),
        ("lengths", [1.0]),
        ("cosines", [0.701]),
        ("cosines", [-1.01]),
        ("cosines", [np.nan]),
        ("cosines", [True]),
    ):
        with pytest.raises(ValueError):
            validate(row, {**value, name: bad}, "local")
    for key in value:
        with pytest.raises(ValueError):
            validate(row, {k: v for k, v in value.items() if k != key}, "local")
    for col in range(4, 7):
        bad = deepcopy(value)
        bad["sites"][0][col] = 1e-12
        with pytest.raises(ValueError, match="Disabled"):
            validate(row, bad, "local")
        validate(row, bad, "all")
    with pytest.raises(ValueError):
        validate(row, value, "off")
    with pytest.raises(ValueError):
        model.export(y, 2, w, "local")
    with pytest.raises(ValueError):
        model.export(y, 0, w, "local")
    with pytest.raises(ValueError):
        model.export(y, 1, w, "off")


def test_switching_weights_invalidates_only_weight_dependent_results():
    _, _, model = graph("CCO")
    y = np.zeros((9, 259))
    y[:, 0] = np.linspace(-0.1, 0.1, 9)
    y[:, 3] = 0.2
    w = weights(256, "local")
    arm = "local"
    first = model.export(y, 1, w, arm)
    # Serialization must not hand out a mutable view of cached references.
    first["lengths"][0] = 10.0
    first = model.export(y, 1, w, arm)
    assert first["lengths"][0] < 2.85
    for key, change in (("length", 0.01), ("cosine", 0.1), ("center", 0.1), ("pcs", 0.2)):
        w[key].flat[0] += change
        result = model.export(y, 1, w, arm)
        assert result != first
        w[key].flat[0] -= change
        np.testing.assert_allclose(model.export(y, 1, w, arm)["lengths"], first["lengths"])
    y[:, 3] += 0.2
    assert model.export(y, 1, w, arm)["lengths"] != first["lengths"]
    w["local"][0] += 0.3
    local = model.export(y, 1, w, arm)
    full = model.export(y, 1, weights(256, "all"), "all")
    assert local["lengths"] == full["lengths"] and local["cosines"] == full["cosines"]
    assert local["sites"] != full["sites"]
