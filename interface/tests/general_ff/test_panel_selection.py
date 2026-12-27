"""Size, charge and atom correspondence for the small and paired QM panels."""

from __future__ import annotations

import importlib

import numpy as np
import pytest


@pytest.mark.parametrize(
    ("panel", "source", "size", "charge"),
    [
        ("panel", "CCc1ccccc1", 18, 0),
        ("ion_panel", "CC[NH2+]CCCc1ccccc1", 30, 1),
    ],
)
def test_aromatic_bonds_are_not_atom_maps(panel, source, size, charge):
    chemistry = importlib.import_module("chemistry")
    selector = importlib.import_module(panel)
    # MolPy may explicitly mark aromatic bonds using the same ':' as an atom map.
    text = chemistry.explicit_smiles(source)
    mol = chemistry.mapped_mol(text)
    assert mol.n_atoms == size
    assert mol.net_formal_charge() == charge
    assert selector.eligible(mol)
    assert selector.eligible(chemistry.reorder(mol, list(reversed(range(size)))))


@pytest.mark.parametrize(
    ("panel", "source"),
    [
        ("panel", "CN"),
        ("panel", "CCCc1ccccc1"),
        ("panel", "CCBr"),
        ("ion_panel", "CCNCCCc1ccccc1"),
        ("ion_panel", "[NH3+]CCCCCCCc1ccccc1"),
        ("ion_panel", "CC[NH2+]CCCc1cccc(Br)c1"),
        ("ion_panel", "[O-][N+](=O)CCCCc1ccccc1"),
    ],
)
def test_panel_rejects_out_of_scope_graphs(panel, source):
    chemistry = importlib.import_module("chemistry")
    selector = importlib.import_module(panel)
    assert not selector.eligible(chemistry.mapped_mol(chemistry.explicit_smiles(source)))


def test_paired_conformers_compare_bonds_by_mapped_endpoints():
    chemistry = importlib.import_module("chemistry")
    panel = importlib.import_module("transfer_panel")
    mol = chemistry.mapped_mol(chemistry.explicit_smiles("CC=O"))
    graph = {k: v.tolist() for k, v in chemistry.features(mol).items()}
    graph["pairs"] = [pair[::-1] for pair in reversed(graph["pairs"])]
    graph["edge"].reverse()
    assert panel.matches_graph(mol, graph)
    graph["edge"][0][0] += 1
    assert not panel.matches_graph(mol, graph)
    graph["edge"][0][0] -= 1
    graph["pairs"][0] = graph["pairs"][1]
    assert not panel.matches_graph(mol, graph)


def test_primary_scan_validates_graph_before_selection():
    catalog = importlib.import_module("pyramidal.catalog")
    assert catalog.eligible("[N:1]([H:2])([H:3])[C:4]([H:5])=[O:6]")
    assert not catalog.eligible("c1ccncc1")
    with pytest.raises(ValueError, match="connected"):
        catalog.eligible("C.C")


def test_spice_fragment_screen_resolves_cross_component_ring_numbers():
    spice = importlib.import_module("scaffold_spice")
    joined = "[C:1]1([H:3])([H:4])[H:5].[C:2]1([H:6])([H:7])[H:8]"
    assert spice.exclusion(joined, 10, True) is None
    assert spice.exclusion(joined, 9, True) == "size_or_carbon"
    assert spice.exclusion(joined, 10, False) == "no_scf"
    assert spice.exclusion("CC.CCC", 10, True) == "fragments"


def test_qm_geometry_identifies_displaced_atom_by_map_number():
    chemistry = importlib.import_module("chemistry")
    guard = importlib.import_module("qm_geometry")
    mol = chemistry.mapped_mol("[H:2][O:1][H:3]")
    water = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    assert not guard.findings(mol, water)
    water[1, 0] = 3.2
    assert guard.findings(mol, water) == [{"kind": "long_bond", "maps": [1, 2], "distance_A": 3.2}]
    water[1] = water[2]
    assert guard.findings(mol, water) == [
        {"kind": "short_contact", "maps": [2, 3], "distance_A": 0.0}
    ]
    water[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        guard.findings(mol, water)


def test_qm_geometry_preserves_specified_chirality():
    chemistry = importlib.import_module("chemistry")
    guard = importlib.import_module("qm_geometry")
    mol = chemistry.mapped_mol(chemistry.explicit_smiles("F[C@](Cl)(Br)I"))
    x = chemistry.coordinates(mol, 140)
    assert not guard.findings(mol, x)
    reflected = x * [-1.0, 1.0, 1.0]
    assert [r["kind"] for r in guard.findings(mol, reflected)] == ["stereo"]
