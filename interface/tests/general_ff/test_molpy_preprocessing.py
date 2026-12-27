"""Native preprocessing and replay checks that need no reference data or MD engine."""

from __future__ import annotations

import ast
import hashlib
import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    bench = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for name in ("amoeba", "penetration", "scaling", "transfer"):
        monkeypatch.syspath_prepend(str(bench / name))
    monkeypatch.syspath_prepend(str(bench))
    return importlib.import_module


def test_preprocessing_does_not_fall_back_to_other_chemistry_toolkits(api):
    """Catch optional imports even on machines with no alternative toolkit installed."""
    root = Path(api("chemistry").__file__).parent
    toolkits = {"rdkit", "openbabel", "pybel"}
    imports = []
    for path in root.rglob("*.py"):
        source = path.read_bytes()
        if not any(name.encode() in source for name in toolkits):
            continue
        # Historical version fields and external benchmark metadata are not imports.
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module or ""]
            elif (
                isinstance(node, ast.Call)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and (
                    getattr(node.func, "id", "") in {"__import__", "import_module"}
                    or getattr(node.func, "attr", "") == "import_module"
                )
            ):
                names = [node.args[0].value]
            else:
                continue
            for name in names:
                if name.partition(".")[0] in toolkits:
                    imports.append((str(path.relative_to(root)), node.lineno, name))
    assert not imports, f"Implement the missing functionality in MolPy. Found imports {imports}"


@pytest.mark.parametrize(
    "smiles",
    [
        "F[C@](Cl)(Br)I",
        r"C/C=C(C)\C=N\O",
        r"[H]/N=C1/SC=CN1CC",
        r"N/N=C1\ONC(C)=N1",
        "C1=CC=CC=C1-c1ccccc1",
        "[2H]O[H]",
    ],
)
def test_order_maps_smiles_and_stereo(api, smiles):
    c = api("chemistry")
    mp = api("molpy")
    graph = c.mapped_mol(c.explicit_smiles(smiles))
    assert isinstance(graph, mp.Atomistic)
    reverse = c.reorder(graph, range(graph.n_atoms - 1, -1, -1))
    decoded = c.mapped_mol(c.mapped_text(reverse))
    assert c.numbers(decoded) == c.numbers(graph)[::-1]
    np.testing.assert_array_equal(
        c.adjacency(decoded, use_order=True),
        c.adjacency(graph, use_order=True)[::-1, ::-1],
    )
    assert sorted(c.correspondence(graph, decoded)) == list(range(graph.n_atoms))
    assert c.canonical_text(decoded) == c.canonical_text(graph)
    assert c.group_key(graph) == c.group_key(decoded)
    assert not any("atom_map" in a for a in graph.atoms)


def test_packed_class_sizes_do_not_mix_molecules_or_depend_on_label_gaps(api):
    packed = api("packed")
    torch = api("torch")
    labels = torch.tensor([0, 1, 1, 3, 4, 4, 4])
    assert packed.class_sizes(labels).tolist() == [1, 2, 2, 1, 3, 3, 3]
    assert packed.class_sizes(torch.tensor([2**42, 17, 2**42])).tolist() == [2, 1, 2]
    with pytest.raises(ValueError, match="negative"):
        packed.class_sizes(torch.tensor([0, -1]))


def test_ordered_ranks_keep_the_linker_separate_from_equivalent_ring_sites(api):
    c = api("chemistry")
    mol = c.mapped_mol(c.explicit_smiles("C1CC1CCC2CC2"))
    rank = c.features(mol)["equivalent"]
    assert rank[0] == rank[1] == rank[6] == rank[7]
    assert rank[3] == rank[4] != rank[0]
    order = np.random.default_rng(157).permutation(mol.n_atoms)
    other = c.reorder(mol, order.tolist())
    np.testing.assert_array_equal(c.features(other)["equivalent"], rank[order])


def test_stereo_resolution_and_scaffolds(api):
    c = api("chemistry")
    for x, y in (("F[C@](Cl)(Br)I", "F[C@@](Cl)(Br)I"), ("F/C=C/F", r"F/C=C\F")):
        a, b = [c.mapped_mol(c.explicit_smiles(s)) for s in (x, y)]
        assert not c.correspondence(a, b)
        assert c.correspondence(a, b, stereo=False)
        assert c.group_key(a) == c.group_key(b)
        assert c.canonical_text(a) != c.canonical_text(b)
    benzene, phenol, pyridine = [c.read_graph(s) for s in ("C1=CC=CC=C1", "Oc1ccccc1", "n1ccccc1")]
    assert c.group_key(benzene) == c.group_key(phenol) != c.group_key(pyridine)
    assert c.canonical_text(c.read_graph("N1C=CC=C1")) == c.canonical_text(
        c.read_graph("[nH]1cccc1")
    )


@pytest.mark.parametrize(
    "bad", ["[C:1]", "[OH2:1]", "[H:1][H:1]", "O", "C.C", "[H:2][H:3]", "CC extra", ""]
)
def test_explicit_contract(api, bad):
    with pytest.raises(ValueError):
        api("chemistry").mapped_mol(bad)


@pytest.mark.parametrize("method", ["MMFF94", "MMFF94s", "UFF"])
def test_empirical_field_and_force_sign(api, method):
    c = api("chemistry")
    a = c.mapped_mol(c.explicit_smiles("CP(=O)(O)O"))
    a.coords = c.coordinates(a, 31)
    b = c.reorder(a, range(a.n_atoms - 1, -1, -1))
    field = c.potential(a, method)
    x = a.coords.copy().ravel()
    e, force = field.evaluate(x)
    er, fr = c.potential(b, method).evaluate(b.coords.ravel())
    assert np.isfinite(e) and er == pytest.approx(e, abs=1e-9)
    np.testing.assert_allclose(force, fr[::-1], rtol=0, atol=1e-9)
    dx = np.linspace(-0.3, 0.5, x.size)
    h = 1e-6
    diff = (field.evaluate(x + h * dx)[0] - field.evaluate(x - h * dx)[0]) / (2 * h)
    assert diff == pytest.approx(-force.ravel() @ dx, abs=5e-6)


def test_coordinate_graph_rejects_invalid_nuclear_charges_and_ambiguous_bonds(api):
    c = api("chemistry")
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    for z in ([6.5, 1], ["6", "1"], [0, 1], [-1, 1], [2**32 + 6, 1], [119, 1]):
        with pytest.raises(ValueError):
            c.geometry_graph(z, xyz, 1.25)
    with pytest.raises(ValueError, match="Ambiguous"):
        c.geometry_graph([1, 1], xyz, 1.7, confirm=(1.5,))
    pair = c.geometry_graph(np.array([8, 1], dtype=np.uint8), xyz[::-1], 1.25)
    assert c.numbers(pair) == [8, 1]
    np.testing.assert_array_equal(pair.coords, xyz[::-1])
    np.testing.assert_array_equal(pair.topology().bonds(), [[0, 1]])
    assert pair.bonds["bond_number"].tolist() == [1]


def test_fragment_connectivity_is_explicit_and_in_input_order(api):
    bare = api("nonbonded.panel_des").bare
    symbols = ("O", "H", "H")
    for bad in [
        [(0, 1), (1, 0)],
        [(0, 1), (2, 2)],
        [(1, -1)],
        [(0, 3)],
        [(0.5, 1)],
        [(0, 1, 2)],
    ]:
        with pytest.raises(ValueError):
            bare(symbols, bad)
    mol = bare(symbols, ((2, 0), (0, 1)))
    np.testing.assert_array_equal(mol.atomic_numbers(), [8, 1, 1])
    np.testing.assert_array_equal(mol.topology().bonds(), [[2, 0], [0, 1]])
    np.testing.assert_array_equal(mol.atoms["h_count"], [0, 0, 0])
    assert bare(["Cl"], ()).n_bonds == 0


def test_sdf_geometry_roundtrip_and_invalid_input(api, tmp_path):
    c = api("chemistry")
    mol = c.mapped_mol(c.explicit_smiles("CCO"))
    c.relax(mol, 17)
    path = tmp_path / "molecule.sdf"
    c.write_sdf(path, mol, "ethanol")
    (copy,) = c.sdf_molecules(path)
    assert c.numbers(copy) == c.numbers(mol)
    np.testing.assert_allclose(copy.coords, mol.coords, atol=5.1e-5)
    np.testing.assert_array_equal(c.adjacency(copy), c.adjacency(mol))
    g = c.geometry_graph(c.numbers(mol), mol.coords, 1.25, confirm=(1.30,))
    c.localize(g, charge=0)
    np.testing.assert_array_equal(c.adjacency(g, use_order=True), c.adjacency(mol, use_order=True))
    bad = mol.coords.copy()
    bad[0, 1] = np.nan
    with pytest.raises(ValueError):
        c.geometry_graph(c.numbers(mol), bad, 1.25)
    frame = mol.to_frame()
    frame.meta["sdf_dimension"] = "2D"
    with pytest.raises(ValueError, match="3D"):
        c.sdf_graph(frame, require_3d=True)
    path.write_bytes(b"truncated\n\n\n  3  2  0  0  0  0            999 V2000\n$$$$\n")
    with pytest.raises((ValueError, OSError)):
        list(c.sdf_molecules(path))


def test_molecular_topology_and_invalid_table(api):
    render = api("bonded_profiles.render")
    row = dict(
        bond=[([1, 2], [60.0, 1.0]), ([2, 3], [60.0, 1.0])],
        angle=[([1, 2, 3], [10.0, 109.0])],
        proper=[],
        improper=[],
        one_four=0,
    )
    styles = render.CONVENTIONS["gaff2"]
    assert len(list(render.paths(row, 3, styles))) == 3
    for edit, error in [
        (dict(angle=[]), "Missing graph"),
        (dict(angle=row["angle"] + [([3, 2, 1], [10.0, 109.0])]), "Duplicate angle"),
        (dict(bond=row["bond"][:1]), "Disconnected"),
        (dict(one_four=1), "1-4"),
        (dict(angle=[([2, 1, 3], [10.0, 109.0])]), "Invalid angle"),
    ]:
        with pytest.raises(ValueError, match=error):
            list(render.paths({**row, **edit}, 3, styles))


@pytest.mark.parametrize("polar", [True, False])
def test_lammps_atom_style_and_tinker_ids(api, polar):
    writer = api("nonbonded.pair_export")
    mp = api("molpy")
    table = {"water": dict(z=[8, 1, 1], q=[-0.8, 0.4, 0.4], bonds=[[0, 1], [0, 2]])}
    x = np.array([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    data = writer.geometry(table, x, polar, names=["water"])
    style = "amoeba" if polar else "full"
    assert "Atoms # " + style + "\n" in data
    frame = mp.io.read_lammps_data(data.encode("ascii"), atom_style=style)
    assert frame["atoms"]["id"].tolist() == [1, 2, 3]
    np.testing.assert_allclose(
        frame["atoms"]["charge"], [0.0] * 3 if polar else table["water"]["q"]
    )
    assert frame["bonds"].n_rows == 2
    if polar:
        assert frame["atoms"]["tinker_type"].tolist() == [1, 2, 3]
    else:
        assert "Tinker Types" not in data


def test_bridged_aromatic_features_ignore_atom_order_and_kekule_phase(api):
    c = api("chemistry")
    mp = api("molpy")
    original = c.read_graph("c12ccccc(N2)cccc1")
    expected = c.group_key(original)
    graph = c.mapped_mol(c.explicit_smiles("c12ccccc(N2)cccc1"))
    assert c.group_key(graph) == expected
    assert c.group_key(c.read_graph("C12C=CC=CC(N2)=CC=CC=1")) == expected
    assert c.group_key(c.read_graph("C12=CC=CC=C(N2)C=CC=C1")) == expected
    for shift in range(graph.n_atoms):
        order = np.roll(np.arange(graph.n_atoms)[::-1], shift)
        moved = c.reorder(graph, order.tolist())
        parsed = c.mapped_mol(c.mapped_text(moved))
        result = c.reorder(parsed, np.argsort(order).tolist())
        assert c.group_key(result) == expected
        assert c.orders(result).count(1.5) == 10
        assert mp.perceive.perceive_valence_deficits(result) == [0] * graph.n_atoms
        np.testing.assert_array_equal(c.node_features(result), c.node_features(graph))
        np.testing.assert_array_equal(
            c.adjacency(result, use_order=True), c.adjacency(graph, use_order=True)
        )


def test_previous_mixed_scaffolds_remain_isolated_after_split_or_merge(api, tmp_path):
    s = api("scaffold_registry")
    m = api("scaffold_index")
    x, y, z, one, two, three = (bytes([i]) * 32 for i in range(1, 7))
    mixed = s.FIT | s.HELD
    data = b"".join(
        key + native + bytes([mask])
        for key, native, mask in [(x, one, mixed), (y, one, mixed), (z, three, s.FIT)]
    )
    path = tmp_path / s.NAME
    path.write_bytes(data)
    prior = s.Registry(path, hashlib.sha256(data).hexdigest())
    owners = {x: s.FIT, y: s.HELD, z: s.FIT}
    roles = {one: s.FIT, two: s.HELD, three: s.FIT}
    assert m.preserve_roles(prior, {x: one, y: two, z: three}, owners, roles) == 2
    assert roles == {one: mixed, two: mixed, three: s.FIT}
    roles = {one: s.FIT, two: mixed}
    assert m.preserve_roles(prior, {x: one, y: two, z: two}, owners, roles) == 1
    assert roles == {one: mixed, two: mixed}
    with pytest.raises(ValueError, match="historical role"):
        m.preserve_roles(prior, {z: three}, {z: s.HELD}, {three: s.HELD})


def test_scaffold_registry_integrity_and_role_union(api, monkeypatch, tmp_path):
    s = api("scaffold_registry")
    c = api("chemistry")
    graph = c.read_graph("c1ccccc1")
    native = c.group_key(graph)
    path = tmp_path / s.NAME
    earlier = ["1" * 64, "2" * 64, "8" * 64]
    raw = b"".join(
        bytes.fromhex(name + code) + bytes([mask])
        for name, code, mask in zip(earlier, [native, native, "3" * 64], [3, 3, 2], strict=True)
    )
    path.write_bytes(raw)
    index = s.Registry(path, hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(s, "registry", lambda: index)
    assert s.project(earlier) == {native, "3" * 64}
    assert s.matches(graph, earlier[0]) and s.matches(graph, native)
    assert not s.matches(graph, earlier[2])
    assert all(s.eligible(name, role) is None for name in earlier[:2] for role in (s.FIT, s.HELD))
    assert s.eligible(earlier[2], s.HELD) == "3" * 64
    assert not s.separate(earlier[2], s.FIT)
    # Rehashing the native ID would incorrectly move the held group to fit.
    assert s.partition("3" * 64, set(), set()) == "new_held"
    assert s.partition("3" * 64, {"3" * 64}, set()) == "known_held"
    assert s.partition(native, set(), set()) == "quarantine"
    assert s.partition(native, set(), {native}) == "quarantine"
    assert s.partition("3" * 64, set(), {"3" * 64}) == "reserved"
    with pytest.raises(ValueError, match="outside"):
        s.partition("f" * 64, set(), set())
    with pytest.raises(ValueError):
        s.separate(earlier[0], 3)
    with pytest.raises(ValueError):
        s.native("f" * 64)
    with pytest.raises(ValueError):
        s.native("X" * 64)
    with pytest.raises(ValueError):
        s.Registry(path, "1" * 64)
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError):
        s.Registry(path, hashlib.sha256(raw[:-1]).hexdigest())
    assert s.native(earlier[1]) == native


def test_native_spice_roles_are_disjoint_and_pinned(api, tmp_path):
    spice = api("scaffold_spice")
    mask = {
        "1" * 64: spice.FIT,
        "2" * 64: spice.HISTORY | spice.DEV,
        "3" * 64: 0,
        "4" * 64: spice.CONFIRM,
        "5" * 64: spice.DEV,
    }
    path = tmp_path / spice.NAME
    raw = spice.encode(mask)
    path.write_bytes(raw)
    token = hashlib.sha256(raw).hexdigest()
    groups = spice._read(path, token)
    assert len(groups) == 5
    assert spice.partition("1" * 64, groups) == "fit"
    assert spice.partition("2" * 64, groups) == "mixed"
    assert spice.partition("3" * 64, groups) in ("fit", "dev")
    assert spice.partition("4" * 64, groups) == "confirmation"
    assert spice.partition("5" * 64, groups) == "dev"
    with pytest.raises(KeyError):
        spice.partition("0" * 64, groups)
    with pytest.raises(TypeError):
        groups["1" * 64] = 0
    for data in (raw[:-1], raw[33:] + raw[:33], raw + raw[-33:], raw[:-1] + b"\x80"):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            spice._read(path, hashlib.sha256(data).hexdigest())
    with pytest.raises(ValueError):
        spice._read(path, "f" * 64)


def test_explicit_roles_are_not_reallocated_or_repeated(api, monkeypatch):
    population = api("charge_projection.population")
    monkeypatch.setattr(population, "FIT", 1)
    monkeypatch.setattr(population, "VALIDATE", 1)
    entries = [
        dict(group=str(i), uid=str(i), split=side, net=0)
        for i, side in enumerate(
            ("fit", "fit", "dev", "confirmation", "mixed", "historical", "confirmation")
        )
    ]
    old = [dict(group="old", uid="x", net=-1, split="fit", prior_index=3)]
    rows, test = population.select(entries, old, {"6"}, assigned=True)
    assert population.select(reversed(entries), old, {"6"}, assigned=True) == (rows, test)
    assert {r["pool"] for r in rows} == {"old_fit", "extra_fit", "extra_dev"}
    assert rows[0]["prior_index"] == 3
    assert [r["uid"] for r in test] == ["3"]
    assert next(r for r in rows if r["pool"] == "extra_dev")["uid"] == "2"
    assert all("pool" not in r for r in entries + old)


def test_periodic_tinker_and_flexible_topology_round_trip(api, tmp_path):
    mp = api("molpy")
    periodic = api("native_tables.periodic")
    harmonic = api("native_flexible.harmonic")
    xyz = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0]])
    items = {"water": ("O", [xyz, xyz + 5])}
    tables = {
        "water": dict(q=[-0.8, 0.4, 0.4], z=[8, 1, 1], bonds=[[0, 1], [0, 2]], tinker=[2, 3, 4])
    }
    instances, n = periodic.frame(items, tables, {"water": [1, 2, 2]}, 20.0, tmp_path, amoeba=True)
    path = tmp_path / "system.data"
    velocity = np.arange(18).reshape(-1, 3) * 1e-4
    terms = {
        "water": dict(
            bonds=[[1, 2, 450.0, 1.0], [1, 3, 450.0, 1.0]], angles=[[2, 1, 3, 55.0, 104.0]]
        )
    }
    settings, nb, na = harmonic.write(path, instances, terms, velocity)
    assert n == 6 and (nb, na) == (4, 2) and "angle_coeff" in settings
    frame = mp.io.read_lammps_data(path, atom_style="amoeba")
    np.testing.assert_array_equal(frame["atoms"]["tinker_type"], [2, 3, 4] * 2)
    np.testing.assert_array_equal(frame["atoms"]["type_id"], [1, 2, 2] * 2)
    np.testing.assert_array_equal(frame["atoms"]["mol_id"], [1] * 3 + [2] * 3)
    np.testing.assert_array_equal(frame["angles"]["atomj"], [0, 3])
    np.testing.assert_array_equal(frame.coords, np.vstack((xyz, xyz + 5)))
    for j, k in enumerate(("vx", "vy", "vz")):
        np.testing.assert_array_equal(frame["atoms"][k], velocity[:, j])
    with pytest.raises(ValueError, match="velocities"):
        harmonic.write(path, instances, terms, velocity)


@pytest.mark.parametrize("on", [False, True])
def test_native_xh2_data_uses_mapped_species_and_charges(api, on):
    mp = api("molpy")
    m = api("native_moments")
    xyz = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0]])
    entries = [dict(species="H2S", xyz_A=xyz), dict(species="H2O", xyz_A=xyz + 4)]
    tables = {"H2O": {"q_e": [-0.8, 0.4, 0.4]}, "H2S": {"q_e": [-0.6, 0.3, 0.3]}}
    text = m.coordinates(entries, tables, on)
    data = mp.io.read_lammps_data(text.encode(), atom_style="amoeba" if on else "full")
    atoms = data["atoms"]
    np.testing.assert_array_equal(atoms["type_id"], [3, 4, 4, 1, 2, 2])
    np.testing.assert_array_equal(
        atoms["charge"], np.zeros(6) if on else [-0.6, 0.3, 0.3, -0.8, 0.4, 0.4]
    )
    np.testing.assert_array_equal(data["bonds"]["atomi"], [0, 0, 3, 3])
    if on:
        np.testing.assert_array_equal(atoms["tinker_type"], atoms["type_id"])
    else:
        assert "tinker_type" not in atoms


def water_cell(mp, *, amoeba=True):
    xyz = np.array([[1.0, 2.0, 3.0], [1.9572, 2.0, 3.0], [1.0, 2.9572, 3.0]])
    xyz = np.concatenate((xyz, xyz + 4))
    a = dict(
        id=np.arange(1, 7),
        mol_id=[1, 1, 1, 2, 2, 2],
        type_id=[1, 2, 2, 1, 2, 2],
        mass=[15.999, 1.008, 1.008] * 2,
        charge=[-0.8, 0.4, 0.4] * 2,
        x=xyz[:, 0],
        y=xyz[:, 1],
        z=xyz[:, 2],
    )
    if amoeba:
        a[str(mp.core.keys.TINKER_TYPE)] = np.tile([1, 2, 3], 2)
    frame = mp.Frame(
        blocks={
            "atoms": a,
            "bonds": dict(atomi=[0, 0, 3, 3], atomj=[1, 2, 4, 5], type_id=[1] * 4),
        }
    )
    frame.box = mp.Box.ortho([10.0] * 3)
    return frame


@pytest.mark.parametrize("amoeba", [True, False])
def test_rigid_edits_preserve_charge_layout_and_mapping(api, amoeba):
    mp = api("molpy")
    frames = api("native_tables.frames")
    f = water_cell(mp, amoeba=amoeba)
    source = frames.encode(f, amoeba=amoeba).decode()
    source = source.replace("0.4 ", "0.4 \t ").replace("\n", "\r\n")
    old, new = [-0.8, 0.4, 0.4], [-0.82, 0.41, 0.41]
    output = frames.water_charges(source, old, new, 2, amoeba=amoeba)
    assert output == source.replace("-0.8 ", "-0.82 ").replace("0.4 ", "0.41 ")
    assert frames.water_charges(output, new, old, 2, amoeba=amoeba) == source
    for changed in (
        source.replace("1 1 1 -0.8", "1 2 1 -0.8"),
        source.replace("2 1 2 0.4", "2 1 1 0.4"),
        source.replace("0.4 ", "0.41 ", 1),
        source.replace("1 1 1 2\r\n", "1 1 1 5\r\n"),
    ):
        assert changed != source
        with pytest.raises(ValueError):
            frames.water_charges(changed, old, new, 2, amoeba=amoeba)


def test_polar_water_rigid_strain_and_velocity(api, monkeypatch):
    mp = api("molpy")
    frames = api("native_tables.frames")
    p = api("molecular_virial.pressure")
    series = api("rank_water.series")
    monkeypatch.setattr(p.water, "N", 2)
    monkeypatch.setattr(p.water, "BOX", 10.0)
    f = water_cell(mp)
    text = frames.encode(f, amoeba=True).decode()
    assert p.strain(text, 0.0) == text
    result = p.strain(text, p.SCALE)
    moved = mp.io.read_lammps_data(result.encode(), atom_style="amoeba")
    expected = p.displaced(f.coords.reshape(2, 3, 3), p.SCALE)
    np.testing.assert_array_equal(moved.coords, expected.reshape(6, 3))
    np.testing.assert_array_equal(moved.box.matrix, np.eye(3) * 10.0 * (1 + p.SCALE))
    assert series.coordinates(text, expected, 10.0 * (1 + p.SCALE)) == result
    v = np.arange(18, dtype=float).reshape(-1, 3) / 10
    frames.set_velocity(f, v)
    loaded = frames.encode(f, amoeba=True)
    frames.check_start(text.encode(), loaded)
    with pytest.raises(ValueError):
        frames.check_start(result.encode(), loaded)
    with pytest.raises(ValueError):
        frames.set_velocity(f, v)
    for broken in (
        text.replace("1 1 1 -0.8", "1 2 1 -0.8"),
        text.replace("0 10 ylo", "0 11 ylo"),
        text.replace("2 2\n3 3", "2 3\n3 2"),
    ):
        assert broken != text
        with pytest.raises(ValueError):
            p.strain(broken, 0.0)


def test_alpha_xyz_record_count_titles_and_element_order(api, tmp_path, monkeypatch):
    module = api("response.tensor_source")
    monkeypatch.setattr(module, "SETS", {"qm7b": 2, "showcase_2": 1})
    title = 'Properties=species:S:1:pos:R:3 ccsd_pol="1 2 3 0.1 0.2 0.3"'
    one = f"2\n{title}\nO 1.000000000000001 0.2 0.3\nH 4 5 6\n"
    (tmp_path / "qm7b_coords.xyz").write_text(one * 2)
    (tmp_path / "showcase_2_coords.xyz").write_text(one.replace("ccsd_pol", "b3lyp_pol"))
    records = module.read_xyz(tmp_path)
    assert records["qm7b-0001"]["z"] == [8, 1]
    assert records["qm7b-0001"]["x"][0][0] == 1.000000000000001
    assert records["qm7b-0002"]["duplicate"] == "qm7b-0001"
    assert records["showcase_2-0001"]["method"] == "B3LYP"
    (tmp_path / "qm7b_coords.xyz").write_text(one * 3)
    with pytest.raises(ValueError, match="record count"):
        module.read_xyz(tmp_path)


def test_three_body_known_incomplete_prefix_is_verified(api, tmp_path, monkeypatch):
    from io import BytesIO
    from zipfile import ZipFile

    module = api("three_body.samples")
    name = "short.xyz"
    text = b"3\n1. test\nH 0 0 0\nN 1.1 0 0\n"
    reference = tmp_path / name
    reference.write_bytes(text + b"H 2.2 0 0\n")
    monkeypatch.setattr(module, "ALTERNATE", {name: module.digest(reference)})
    with ZipFile(BytesIO(), mode="w") as archive:
        archive.writestr(name, text)
        symbols, xyz, delta = module.coordinates(tmp_path, archive, name, "01")
        assert symbols == ("H", "N", "H")
        assert xyz.shape == (3, 3) and delta == 0.0
        reference.write_bytes(b"changed")
        with pytest.raises(ValueError, match="backup"):
            module.coordinates(tmp_path, archive, name, "01")


@pytest.mark.parametrize(
    "count,phase,n,checksum",
    [
        (24, 0.0, 131, "eca6049b4f78d9f111b7efb74b402dadd7f73b49433b1be7b9b8aafe6c16f3c1"),
        (48, 0.314159, 262, "755bdeb2f2e89d7409222f807df67590f6166d2c104fef0cbcbf71a3b56e70c2"),
        (16, 0.172, 88, "47e790727d6aa9ff6eaf9d399d7763ddef105cb229a719307a775b2102ae3b32"),
        (80, 0.31, 442, "7babd1e9c416eae8341ebb371c0450aaec428cc6569a02d9007e302c4c7dde78"),
    ],
)
def test_surface_grid_preserves_signed_shells(api, count, phase, n, checksum):
    ref = api("reference")
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.13, 0.0], [0.0, -1.4, 0.6]])
    grid = ref.points([1, 6, 8], x, count=count, phase=phase)
    assert grid.shape == (n, 3)
    assert hashlib.sha256(grid.astype("<f8").tobytes()).hexdigest() == checksum


def test_surface_grid_unregistered_inputs_and_burial_use_molpy(api):
    ref = api("reference")
    mp = api("molpy")
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.8]])
    z = [1, 8]
    native = mp.builder.SurfaceGrid.fibonacci(37, phase=-0.24)
    expected = native.points(x, [1.2, 1.52], [1.7, 1.2], tolerance=1e-9)
    np.testing.assert_array_equal(ref.points(z, x, (1.7, 1.2), 37, phase=-0.24), expected)
    for bad in ([0], [np.inf], []):
        with pytest.raises(ValueError):
            ref.points(z, x, bad)
    with pytest.raises(ValueError):
        ref.points(z, x[:1])
    with pytest.raises(ValueError):
        ref.points(z, x, phase=np.nan)


def test_surface_grid_protocol_input_is_authenticated(api, tmp_path):
    ref = api("reference")
    path = tmp_path / "directions.json"
    path.write_text('{"24-0.0": [[0.0, 0.0, 1.0]]}')
    with pytest.raises(ValueError, match="direction"):
        ref._load_surface_grids(path)


def test_public_identity_checks_all_atoms_without_formula_order_assumptions(api):
    graph = api("long_range.graphs")
    row = {"z": [7, 1, 1, 1]}
    assert graph.same_formula(row, {"MolecularFormula": "NH3"})
    assert graph.same_formula(row, {"MolecularFormula": "H3N"})
    for bad in ("", "H4N+", "H3NH3", "H03N", "nh3", "NH2", None):
        assert not graph.same_formula(row, {"MolecularFormula": bad})


def test_native_identity_normalizes_old_pairs_without_moving_atoms(api):
    identity = api("nonbonded.identity")
    reserve = api("cross_domain.reserve")
    assert identity.native_pair("CO\nO") == identity.native_pair("[H][O][H]\nOC")
    assert reserve.skeleton_id("CO\nO") == reserve.skeleton_id("[H][O][H]\nOC")
    assert identity.native_pair("N\nO") != identity.native_pair("CO\nO")
    original = dict(
        smiles="[O:1]([H:2])[H:3]",
        z=[8, 1, 1],
        net=0,
        bonds=[[2, 0], [1, 0]],
        key="O",
        frames={},
    )
    identity.verify_graph(original)
    assert original["key"] == "O"
    for change in (
        dict(key="N"),
        dict(bonds=[[1, 2], [0, 1]]),
        dict(net=1),
        dict(z=[1, 8, 1]),
        dict(smiles="[O:2]([H:1])[H:3]"),
    ):
        with pytest.raises(ValueError):
            identity.verify_graph(original | change)
    with pytest.raises(ValueError):
        identity.native_pair("O\nN\nC")


def test_cross_domain_deduplication_respects_atom_types_and_pair_identity(api, monkeypatch):
    bench = Path(api("chemistry").__file__).parent
    for name in ("interactions", "scaling", "routed", "medium", "transfer"):
        monkeypatch.syspath_prepend(str(bench / name))
    compare = api("cross_domain.comparison")
    catalog = {"a": {"z": [6, 1, 1]}, "b": {"z": [8]}}
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [4, 1, 1]], dtype=np.float32)
    frames = [x, -x[[0, 2, 1, 3]] + 2, x[[1, 0, 2, 3]], x + [0, 0, 3]]
    rows = [
        dict(pair=pair, start=4 * i, atoms=4, left="a", right="b", label=f"case{i}")
        for i, pair in enumerate(("ab", "ab", "ab", "other"))
    ]
    keep, duplicates = compare.unique_geometry(catalog, rows, np.vstack(frames).astype("f4"))
    assert keep.tolist() == [True, False, True, True]
    assert duplicates == {"case0 / case1": 1}


def test_isolated_uff_energy_is_smooth_at_old_pair_cutoff(api):
    c = api("chemistry")
    # In this open chain the terminal H-H pair spans three bonds and
    # crosses twice the UFF equilibrium separation, 2 * 2.886 Å.
    graph = c.read_graph("[H]OO[H]")
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [4.6, 0.3, 0.1], [5.772, 0.0, 0.0]])
    graph.coords = x
    ff = c.potential(graph, "UFF")
    h = 1e-5
    shift = np.zeros_like(x)
    shift[-1, 0] = h
    left, _ = ff.evaluate((x - shift).ravel())
    right, _ = ff.evaluate((x + shift).ravel())
    _, f = ff.evaluate(x.ravel())
    assert (left - right) / (2 * h) == pytest.approx(f[-1, 0], abs=2e-6)


@pytest.mark.parametrize("smiles", ["F[C@@](Cl)(Br)I", "C[C@H](F)Cl", "F/C=C/F", r"F/C=C\F"])
def test_stereo_inputs_and_map_order(api, smiles):
    c, mp = api("chemistry"), api("molpy")
    render = api("bonded_profiles.render")
    tabulate = api("bonded_profiles.tabulate")
    schema = api("native_tables.schema")
    on_disk = api("permanent_export.coordinates")
    topology = api("permanent_export.topology")
    s = c.explicit_smiles(smiles)
    mol = c.mapped_mol(s)
    z = c.numbers(mol)
    x = c.coordinates(mol, 140)
    edges = mol.topology().bonds()
    row = dict(
        smiles=s,
        z=z,
        bond=[[[int(i) + 1, int(j) + 1], []] for i, j in edges],
        angle=[],
        covalent_A=[mp.Element.by_number(k).covalent for k in z],
    )
    template = topology.Template(dict(z=np.asarray(z), pairs=edges), [], [], s)

    def atoms(x):
        return [[i, k, *p] for i, (k, p) in enumerate(zip(z, x.tolist(), strict=True), 1)][::-1]

    if "@" in s:
        invalid = x * [-1.0, 1.0, 1.0]
    else:
        other = c.mapped_mol(c.explicit_smiles(r"F/C=C\F" if smiles == "F/C=C/F" else "F/C=C/F"))
        invalid = c.coordinates(other, 140)
    item = {"template": "a", "atoms": atoms(x)}
    np.testing.assert_array_equal(render.geometry(row, item), x)
    np.testing.assert_array_equal(on_disk.molecule(template, atoms(x), "test")[0], x)
    xyz = schema.check_molecule(s, [x.tolist()], single_point=True)
    np.testing.assert_array_equal(xyz[0], x)
    for f in (
        lambda: render.geometry(row, dict(item, atoms=atoms(invalid))),
        lambda: on_disk.molecule(template, atoms(invalid), "test"),
        lambda: schema.check_molecule(s, [x.tolist(), invalid.tolist()], single_point=True),
        lambda: tabulate.calibration_frames(row, [x.tolist(), invalid.tolist()]),
    ):
        with pytest.raises(ValueError, match="stereo"):
            f()
    for bad in ([x.tolist()], [[[True] * 3] * len(z)] * 2, [(x * 0.1).tolist()] * 2):
        with pytest.raises(ValueError):
            tabulate.calibration_frames(row, bad)


def test_render_checks_stereo_on_the_same_aromatic_graph_as_the_compiler(api):
    c = api("chemistry")
    render = api("bonded_profiles.render")
    # A directional single bond can flank a formal double bond in a Kekule
    # input. It ceases to specify E/Z once MolPy delocalizes the ring.
    text = "[F:1]/[C:2]1=[C:3](/[F:4])[C:5]([H:9])=[C:6]([H:10])[C:7]([H:11])=[C:8]1[H:12]"
    mol = c.mapped_mol(text)
    assert sum(mol.bonds["bond_type"] == 4) == 6
    xyz = c.coordinates(mol, 140)
    z = c.numbers(mol)
    row = dict(
        smiles=text,
        z=z,
        bond=[(path, []) for path in (mol.topology().bonds() + 1).tolist()],
        angle=[],
        covalent_A=mol.covalent_radii().tolist(),
    )
    atoms = [[i, k, *p] for i, (k, p) in enumerate(zip(z, xyz.tolist(), strict=True), 1)]
    item = dict(template="ring", atoms=atoms[::-1])
    for smiles in (text, c.mapped_text(mol)):
        np.testing.assert_array_equal(render.geometry(dict(row, smiles=smiles), item), xyz)


def test_failed_relaxation_cannot_replace_coordinates_by_a_mirror(api, monkeypatch):
    c = api("chemistry")
    mol = c.mapped_mol(c.explicit_smiles("C[C@H](F)Cl"))
    old = c.coordinates(mol, 501)
    mol.coords = old

    class Optimizer:
        def __init__(self, *args, **kwargs):
            pass

        def minimize_coords(self, x):
            from types import SimpleNamespace

            x[:, 0] *= -1.0
            return SimpleNamespace(converged=True, final_energy=0.0)

    monkeypatch.setattr(c.mp.optimize, "Lbfgs", Optimizer)
    with pytest.raises(c.RelaxationError, match="stereo"):
        c.relax(mol, 142, method="UFF")
    np.testing.assert_array_equal(mol.coords, old)


def test_covalent_batch_and_single_frame_reports(api):
    report = api("permanent_export.coordinates")
    dataset = api("deformation.dataset")
    frames = np.array(
        [
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.5, 0.0]],
            [[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.4, 0.5, 0.0]],
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]],
        ]
    )
    z = [6] * 3
    pairs = [(0, 1), (1, 2)]
    assert dataset.screen(z, pairs, frames) == dict(frames=2, short=2, long=1, contact=2)
    assert [r["maps"] for r in report.inspect(z, pairs, frames[1])] == [[1, 2], [2, 3], [1, 3]]
    assert [r["problem"] for r in report.inspect(z, pairs, frames[2])] == [
        "long bond",
        "short nonbonded contact",
    ]
    assert not report.inspect(z, pairs, frames[0])
    with pytest.raises(ValueError):
        report.inspect(z, pairs, frames)
    for invalid in [
        [(0, 1), (1, 0)],
        [(0, 0), (0, 1), (1, 2)],
        [(0, 1), (1, 3)],
        [(0.0, 1.0), (1.0, 2.0)],
    ]:
        with pytest.raises(ValueError):
            dataset.screen(z, invalid, frames[:1])
    with pytest.raises(ValueError):
        dataset.screen(z, pairs, frames[:0])
    frames[2, 0, 0] = np.nan
    with pytest.raises(ValueError):
        dataset.screen(z, pairs, frames)


def test_disconnected_covalent_graph_rejected_before_label_read(api):
    x = np.array([[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.75, 1.3, 0.0], [8.0, 0.0, 0.0]]])
    with pytest.raises(ValueError, match="Disconnected"):
        api("deformation.dataset").screen([6] * 4, [(0, 1), (1, 2), (2, 0)], x)
