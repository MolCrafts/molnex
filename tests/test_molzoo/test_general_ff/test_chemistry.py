"""Map order, native MolPy perception and frozen graph input conventions."""

import molpy as mp
import numpy as np
import pytest

from molzoo.general_ff import chemistry, graph, vdw


@pytest.mark.parametrize(
    "smiles, reason",
    [
        ("", "SMILES"),
        ("O extra", "SMILES"),
        ("C.O", "connected"),
        ("[H:2]O[H:3]", "map"),
        ("[H:2][O:1][H:2]", "map"),
        ("[H:2][O:1][H:4]", "map"),
        ("[OH2:1]", "hydrogen"),
        ("[AlH3]", "atomic number"),
        ("[CH3]", "closed shell"),
        ("[NH3+]CC(=O)[O-]", "formal_charges"),
        ("[13CH4]", "isotope"),
        ("FP(F)(F)(F)F", "degree"),
        ("C" * 27, "size"),
    ],
)
def test_reject_unsupported_graph(smiles, reason):
    with pytest.raises(ValueError, match=reason):
        chemistry.prepare(smiles)


def test_mapped_input_is_read_once_and_is_reordered_only_in_memory(monkeypatch):
    original = chemistry.read_graph
    calls = []

    def counted(text):
        calls.append(text)
        return original(text)

    monkeypatch.setattr(chemistry, "read_graph", counted)
    text = "[H:3][O:1][H:2]"
    mapped, mol = chemistry.prepare(text)
    assert mapped == text and calls == [text]
    assert isinstance(mol, mp.Atomistic)
    assert chemistry.numbers(mol) == [8, 1, 1]
    assert not any(mol.atoms["atom_map"])
    assert [vdw.NAMES[i] for i in vdw.assign(mol)] == ["O.water", "H.O", "H.O"]


@pytest.mark.parametrize(
    "smiles,tied,terms,near",
    [
        ("[H][H]", (1, 0, 0, 0), (1, 0, 0, 0), 0),
        ("N#CC", (3, 3, 0, 0), (5, 7, 0, 0), 3),
        ("C1CC1", (2, 3, 2, 0), (9, 18, 24, 0), 12),
        ("c1ccccc1", (2, 2, 3, 1), (12, 18, 24, 18), 21),
        ("CC(=O)NC", (7, 10, 8, 2), (11, 18, 16, 6), 16),
    ],
)
def test_expansion_preserves_path_order_and_reuses_features(monkeypatch, smiles, tied, terms, near):
    mapped, mol = chemistry.prepare(smiles)
    saved = chemistry.mapped_mol(mapped)
    features = chemistry.features(mol)
    np.testing.assert_array_equal(features["pairs"], saved.topology().bonds())
    state = np.zeros((mol.n_atoms, 513))
    original = graph.build(saved, state, vdw.INITIAL)
    monkeypatch.setattr(graph, "node_features", lambda *args: pytest.fail("Repeated perception"))
    g = graph.build(mol, state, vdw.INITIAL, node=features["node"])
    assert g.counts == tied and int(g.onefour.sum()) == near
    for left, right in zip(g.inputs(), original.inputs(), strict=True):
        np.testing.assert_array_equal(left, right, strict=True)
    for name, size in zip(("bond", "angle", "proper", "improper"), terms, strict=True):
        group = getattr(g, name)
        assert len(group.index) == len(group.owner) == size
        assert set(group.owner) == set(range(group.count))
        np.testing.assert_array_equal(group.index, getattr(original, name).index)


@pytest.mark.parametrize("charge", [[3.0, -3.0], [1e-9, 0.0], [float("nan"), 0.0]])
def test_reject_unphysical_charge(charge):
    _, mol = chemistry.prepare("[H][H]")
    state = np.zeros((2, 513))
    state[:, 0] = charge
    with pytest.raises(ValueError):
        graph.build(mol, state, vdw.INITIAL)


@pytest.mark.parametrize("smiles", ["F[C@@](Cl)(Br)I", "F/C=C/F", r"F/C=C\F"])
def test_molpy_sdf_stereo_roundtrip_in_memory(smiles):
    text, mol = chemistry.prepare(smiles)
    mol.coords = chemistry.coordinates(mol, 140)
    frame = mol.to_frame()
    frame.meta["sdf_dimension"] = "3D"
    data = bytearray()
    mp.io.write_sdf(data, frame)
    with mp.io.sdf.SdfReader(bytes(data)) as frames:
        restored = chemistry.sdf_graph(frames[0], require_3d=True)
    np.testing.assert_allclose(restored.coords, mol.coords, atol=5.1e-5)
    assert chemistry.mapped_text(restored) == text
    if "@" in text:
        frame.coords = mol.coords * [-1, 1, 1]
        with pytest.raises(ValueError, match="stereo"):
            chemistry.sdf_graph(frame, require_3d=True)
    frame.meta["sdf_dimension"] = "2D"
    with pytest.raises(ValueError, match="3D"):
        chemistry.sdf_graph(frame, require_3d=True)


@pytest.mark.parametrize("smiles", ["C[C@H](F)Cl", "F/C=C/F"])
def test_native_sdf_hydrogen_expansion_preserves_3d_input(smiles):
    mapped, complete = chemistry.prepare(smiles)
    heavy = chemistry.read_graph(smiles)
    expected = chemistry.coordinates(complete, 140)[: heavy.n_atoms]
    heavy.coords = expected
    frame = heavy.to_frame()
    frame.meta["sdf_dimension"] = "3D"
    data = bytearray()
    mp.io.write_sdf(data, frame)
    with mp.io.sdf.SdfReader(bytes(data)) as frames:
        restored = chemistry.sdf_graph(frames[0], require_3d=True, add_hydrogens=True)
    np.testing.assert_allclose(restored.coords[: heavy.n_atoms], expected, atol=5.1e-5)
    assert chemistry.mapped_text(restored) == mapped
