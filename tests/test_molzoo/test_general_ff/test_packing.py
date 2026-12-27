"""Batch offsets must preserve graph boundaries, ties and coefficient ordering."""

import numpy as np
import pytest
import torch

from molzoo.general_ff import chemistry, graph, packing, vdw


def molecule(text):
    mol = chemistry.prepare(text)[1]
    return mol, chemistry.features(mol)


def test_disjoint_atom_graphs_keep_molpy_indices_and_equivalence_classes():
    mol, f = molecule("O")
    n = mol.n_atoms
    expected = f["pairs"].copy()
    g = packing.atoms([mol, mol], [f, f], (1, 8))
    assert g.sizes == (n, n)
    np.testing.assert_array_equal(g.left, np.r_[expected[:, 0], n + expected[:, 0]])
    np.testing.assert_array_equal(g.right, np.r_[expected[:, 1], n + expected[:, 1]])
    np.testing.assert_array_equal(g.equivalent, np.r_[f["equivalent"], f["equivalent"] + n])
    np.testing.assert_array_equal(g.count[:, 0], [1, 2, 2] * 2)
    np.testing.assert_array_equal(f["pairs"], expected)
    np.testing.assert_array_equal(g.cues[:, 3], np.full(n * 2, n / 32))


@pytest.mark.parametrize("field", ["pairs", "equivalent"])
def test_local_reference_cannot_escape_into_next_molecule(field):
    mol, f = molecule("CC")
    bad = f[field].copy()
    bad.flat[0] = mol.n_atoms
    with pytest.raises(ValueError, match="outside graph"):
        packing.atoms([mol, mol], [{**f, field: bad}, f], (1, 6))


def test_inconsistent_atom_features_rejected():
    mol, f = molecule("CC")
    with pytest.raises(ValueError, match="unsupported element"):
        packing.atoms([mol], [f], (1,))
    for key, val, reason in (
        ("edge", f["edge"].astype(np.float32), "neutral"),
        ("node", f["node"] * np.nan, "neutral"),
        ("formal", f["formal"] + 1, "neutral"),
        ("equivalent", f["equivalent"][:-1], "features"),
    ):
        with pytest.raises(ValueError, match=reason):
            packing.atoms([mol], [{**f, key: val}], (1, 6))


@pytest.mark.parametrize("key, col, delta", [(1, 0, -1), (4, 2, 1000), (7, 1, 0.5), (10, 3, 1000)])
def test_valence_training_references_are_exact_local_integers(key, col, delta):
    mol, _ = molecule("CC(=O)N")
    g = graph.build(mol, np.zeros((mol.n_atoms, 513)), vdw.INITIAL)
    rows = [a.astype(np.float32) for a in g.inputs()]
    rows[key][0, col] = delta
    with pytest.raises(ValueError, match="graph reference"):
        packing.valence([rows, rows], torch.float32)


def test_selector_places_constant_in_first_unused_column():
    counts = np.array([[1, 0, 0, 0], [2, 1, 1, 2], [1, 1, 0, 0]])
    actual = packing.coefficient_indices(counts, 16)
    assert actual[0].tolist() == [0, 1, 21] + [20] * 13
    assert actual[1].tolist() == [2, 3, 4, 5, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19, 21, 20]
    assert actual[2].tolist() == [6, 7, 10, 11, 21] + [20] * 11
    with pytest.raises(ValueError, match="constant"):
        packing.coefficient_indices(counts, 14)
