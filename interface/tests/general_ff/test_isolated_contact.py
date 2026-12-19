"""Physical branch isolation, canonical geometry binding and compact support."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import molpy as mp
import numpy as np
import pytest


@pytest.fixture
def module(monkeypatch):
    folder = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for child in (
        "scaling",
        "routed",
        "interactions",
        "amoeba",
        "transfer",
        "response",
        "penetration",
        "periodic",
        "matched",
        "medium",
        "",
    ):
        monkeypatch.syspath_prepend(str(folder / child))
    return importlib.import_module


def test_graph_position_binding(module):
    binding = module("isolated_contact.binding")
    chem = module("chemistry")

    # Propane. The two terminal carbons are chemically equivalent, while
    # exchanging one of them with the central carbon is not a graph symmetry.
    smiles = "[C:1]([H:4])([H:5])([H:6])[C:2]([H:7])([H:8])[C:3]([H:9])([H:10])[H:11]"
    rng = np.random.default_rng(114)
    x = rng.normal(size=(11, 3))
    geom = binding.fingerprint(smiles, x)
    rotation = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    assert binding.fingerprint(smiles, x @ rotation + 3.2) == geom
    assert binding.fingerprint(smiles, -x) != geom
    perm = rng.permutation(len(x))
    mol = chem.mapped_mol(smiles)
    for j, i in enumerate(perm):
        mol.atoms[int(i)]["atom_map"] = j + 1
    alternate = mp.io.smiles.write_smiles(
        mol, canonical=False, hydrogens="explicit_all", include_stereo=True
    )
    assert binding.fingerprint(alternate, x[perm]) == geom
    wrong = x.copy()
    wrong[[0, 1]] = wrong[[1, 0]]
    # This negative passes the old, element-only index.
    blocks = module("isolated_contact.blocks")
    assert blocks.identity(smiles, x) == blocks.identity(smiles, wrong)
    assert binding.fingerprint(smiles, wrong) != geom
    with pytest.raises(ValueError, match="degeneracy"):
        binding.fingerprint(smiles, np.zeros_like(x))


def test_radial_readout_and_force(module):
    e = module("isolated_contact.electrostatic")
    a = [0.15, 4.0, 2.6, 0.0, 0.0, 0.0, 0.0, 3.2, 1.3, -0.6, 0.3, -0.7]
    b = [-0.12, 6.0, 3.2, 0.0, 0.0, 0.0, 0.0]

    def calculate(x):
        return e.adjusted(x, a, b, 332.06371, taper=14.0, cut=16.0)

    r = np.array([1.8, 2.1, 3.2, 3.2 * 1.36, 5.0, 13.0, 15.0, 16.0])
    value, force = calculate(r)
    step = 1.0e-5
    fd = (calculate(r - step)[0] - calculate(r + step)[0]) / (2 * step)
    np.testing.assert_allclose(force, fd, rtol=2.0e-7, atol=2.0e-8)
    base = e.pair_export.pair_value(r, a[:7], b, 332.06371, taper=14.0, cut=16.0)
    assert abs(base[0][0] - value[0]) > 1.0e-4
    for v, z in zip((value, force), base, strict=True):
        np.testing.assert_array_equal(v[3:], z[3:])
    a[3] = 0.01
    with pytest.raises(ValueError, match="radial"):
        calculate(r)


def test_restricted_schema_and_switches(module, tmp_path):
    m = module("isolated_contact.contact")
    path = tmp_path / "request.json"
    body = dict(molecules=[{}, {}], profile="gas16", steps=0)
    path.write_text(json.dumps(body))
    assert m.request(path) == body
    for extra in (
        dict(steps=False),
        dict(permanent_rank=0),
        dict(steps=1),
        dict(polarization=True),
    ):
        path.write_text(json.dumps(body | extra))
        with pytest.raises(ValueError):
            m.request(path)
    path.write_text('{"steps":0,' + json.dumps(body)[1:])
    with pytest.raises(ValueError, match="Repeated"):
        m.request(path)
    with pytest.raises(ValueError, match="explicitly"):
        m.dispatch("JS", body, tmp_path)
    for mode in "SP":
        export, cfg = m.dispatch(mode, body, tmp_path)
        assert export.__name__ == "offline.matched"
        assert cfg["polarization"] == (mode == "P")
    _, req = m.dispatch("J", body, tmp_path)
    assert req == dict(body, permanent_rank=2)


def test_diagonal_and_offdiagonal_blocks(module, tmp_path):
    b = module("isolated_contact.blocks")
    rng = np.random.default_rng(114)
    root = tmp_path / "114J"
    root.mkdir()
    elements = [1, 7]
    for z in elements:
        np.save(root / f"center-{z}.npy", np.zeros(256))
    np.save(root / "projection.npy", rng.normal(size=(256, 8)))
    w = rng.normal(size=(12, 12, 4))
    w = (w + w.swapaxes(0, 1)) / 2
    positions = b.shape(elements)
    for i, j in [(i, j) for i in positions for j in positions if i <= j]:
        a = w[positions[i], positions[j]]
        if i == j:
            a = a[np.triu_indices(len(a))]
        np.save(root / f"pair-{i}-{j}.npy", a)
    assert sorted(x.name for x in root.iterdir()) == sorted(b.names(elements))
    p = b.matrix(tmp_path, elements)
    np.testing.assert_array_equal(p[2], w)
    h = rng.normal(size=(2, 256))
    left = b.encode([1, 7], [0.3, -0.3], h, p)
    right = b.encode([7], [0.0], h[:1], p)
    np.testing.assert_allclose(b.pair(left, right, w), b.pair(right, left, w).swapaxes(0, 1))
    with pytest.raises(ValueError):
        b.encode([8], [0.0], h[:1], p)
    with pytest.raises(ValueError):
        b.names([7, 1])
    np.save(root / "pair-1-7.npy", np.zeros((2, 2, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="Bad contact block"):
        b.matrix(tmp_path, elements)
