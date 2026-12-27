"""Coordinate validation and reuse with synthetic tables and no model assets."""

from copy import deepcopy

import molpy as mp
import numpy as np
import pytest

from molzoo.general_ff import chemistry, contacts, graph, physics, render, tables, validation, vdw


def template(smiles):
    text, mol = chemistry.prepare(smiles)
    state = np.zeros((mol.n_atoms, 513))
    state[:, 0] = np.linspace(-0.3, 0.3, mol.n_atoms)
    g = graph.build(mol, state, vdw.INITIAL)
    spec = tables.Template(text, g, dict.fromkeys(vdw.NAMES, 1))
    return spec.row(g, physics.prior(g), physics.INTERNAL, {}), chemistry.coordinates(mol, 140)


def frame(name, row, xyz):
    atoms = [[i, z, *x] for i, (z, x) in enumerate(zip(row["z"], xyz.tolist(), strict=True), 1)]
    return {"template": name, "atoms": atoms}


@pytest.fixture
def mixture():
    table = tables.header("internal", "test")
    w, x = template("O")
    h, y = template("[H][H]")
    table["templates"] = {"water": w, "hydrogen": h}
    poses = {
        "instances": [
            frame("water", w, x),
            frame("hydrogen", h, y + [4, 0, 0]),
            frame("water", w, x + [8, 1, 0]),
        ]
    }
    return table, poses


def test_prepared_table_snapshots_rows_and_validates_each_stack_once(mixture, monkeypatch):
    table, poses = mixture
    original = render.render(table, poses, forces=True)
    prepared = render.PreparedTable(table)
    calls = []
    validate = render.Geometry.validate

    def note(self, points):
        calls.append(points.shape)
        return validate(self, points)

    monkeypatch.setattr(render.Geometry, "validate", note)
    # Later edits to the JSON source must not change an existing snapshot.
    row = table["templates"]["water"]
    row["bond"][0][1][0] += 1
    row["charge_e"][0] += 1
    row["covalent_A"][0] *= 3
    row["z"].reverse()
    for item in poses["instances"]:
        item["atoms"].reverse()
    assert prepared.render(poses, forces=True) == original
    assert calls == [(2, 3, 3), (2, 3)]
    assert "write_dump" in original["system.in"]
    assert "write_dump" not in prepared.render(poses)["system.in"]
    with pytest.raises(ValueError):
        render.PreparedTable(table)


def test_hydrogen_only_has_no_angle_and_rejects_empty_bonds(mixture):
    table, poses = mixture
    row = table["templates"]["hydrogen"]
    assert not row["angle"]
    deck = render.render(table, {"instances": poses["instances"][1:2]})
    assert "angle_style" not in deck["system.in"]
    row["bond"].clear()
    with pytest.raises(ValueError, match="bonds"):
        render.PreparedTable(table)


@pytest.mark.parametrize("kind", ["angle", "proper", "improper"])
def test_missing_entire_term_family_is_rejected(kind):
    table = tables.header("internal", "test")
    row, _ = template("c1ccccc1")
    table["templates"]["A"] = row
    assert row[kind]
    row[kind].clear()
    with pytest.raises(ValueError, match="issing"):
        render.PreparedTable(table)


@pytest.mark.parametrize("name", ["map", "element", "nonfinite", "units", "overlap", "axis"])
def test_reuse_rechecks_later_frames_and_recovers_from_bad_request(mixture, name):
    table, poses = mixture
    prepared = render.PreparedTable(table)
    expected = prepared.render(poses)
    bad = deepcopy(poses)
    atoms = bad["instances"][-1]["atoms"]
    if name == "map":
        atoms[2][0] = atoms[0][0]
    elif name == "element":
        atoms[0][1] = 6
    elif name == "nonfinite":
        atoms[1][2] = float("inf")
    elif name == "units":
        for atom in atoms:
            atom[2:] = [v / 10 for v in atom[2:]]
    elif name == "overlap":
        atoms[:] = bad["instances"][0]["atoms"]
    elif name == "axis":
        atoms[2][2:] = (2 * np.array(atoms[0][2:]) - atoms[1][2:]).tolist()
    with pytest.raises(ValueError):
        prepared.render(bad)
    with pytest.raises(ValueError):
        contacts.evaluate(prepared, bad, "inner")
    assert prepared.render(poses) == expected


@pytest.mark.parametrize("smiles", ["C[C@H](F)Cl", "F/C=C/F"])
def test_molpy_stereo_checked_across_every_frame(smiles):
    row, xyz = template(smiles)
    geometry = render.Geometry(row)
    xyz2 = xyz + [6.0, -1.0, 0.0]
    geometry.validate(np.stack([xyz, xyz2]))
    wrong = xyz * [-1, 1, 1] if "@" in smiles else template(r"F/C=C\F")[1]
    with pytest.raises(ValueError, match="stereo"):
        geometry.validate(np.stack([xyz, xyz2, wrong]))


def test_contact_binding_skips_native_writer_and_checks_all_instances(mixture, monkeypatch):
    table, poses = mixture
    prepared = render.PreparedTable(table)
    monkeypatch.setattr(mp.io, "write_lammps_inputs", lambda *a, **k: pytest.fail("Native deck"))
    groups = contacts.atoms(prepared, poses)
    assert list(map(len, groups)) == [3, 2, 3]
    for core, settings in [("lj", None), ("inner", contacts.SHORT)]:
        expected = contacts.compute(groups, settings, forces=True)
        actual = contacts.evaluate(table, poses, core, True)
        assert validation.encode(actual)
        assert actual == {
            "core": core,
            "intermolecular_only": True,
            **expected,
        }
        assert "forces_kcal_per_A" not in contacts.evaluate(prepared, poses, core)
    with pytest.raises(ValueError, match="two molecular"):
        contacts.evaluate(prepared, {"instances": poses["instances"][:1]}, "inner")


def test_overlap_sweep_matches_molpy_at_the_cutoff():
    rng = np.random.default_rng(849)
    cutoff = np.nextafter(0.25, np.inf)
    distances = [np.nextafter(0.25, 0), 0.25, cutoff, np.nextafter(cutoff, np.inf), 0.251]
    for axis in range(3):
        for r in distances:
            points = np.zeros((64, 3))
            points[:, axis] = np.arange(len(points)) * 2.0
            points[0, axis] = -r
            points[1, axis] = 0.0
            rng.shuffle(points)
            box = mp.Box.bounding(points, padding=[8.0] * 3, pbc=[False] * 3)
            search = mp.core.NeighborList(cutoff, brute_force=True)
            search.build(points, box)
            if search.neighbors().n_pairs:
                with pytest.raises(ValueError, match="Overlapping"):
                    render._check_overlap(points, box)
            else:
                render._check_overlap(points, box)


def test_overlap_sweep_handles_vacuum_and_dense_projection_without_a_cell_grid(monkeypatch):
    # Never let a regression allocate grid cells over a mostly empty region.
    original = mp.core.NeighborList

    def forbid_grid(cutoff, *, brute_force=False):
        assert brute_force, "Volume-dependent neighbor grid"
        return original(cutoff, brute_force=True)

    monkeypatch.setattr(mp.core, "NeighborList", forbid_grid)
    sparse = np.zeros((608, 3))
    sparse[:, 2] = 1e11 * np.arange(len(sparse))
    dense = np.indices((12, 12, 12)).reshape(3, -1).T.astype(float)
    space = mp.Box(mp.core.Cell.undefined())
    cutoff = np.nextafter(0.25, np.inf)
    for cloud in (sparse, dense):
        # The final slab contains a near miss, then a pair exactly at the limit.
        final = cloud.max(0) + 2.0
        pts = np.vstack((cloud, final, final + [0.251, 0.0, 0.0]))
        render._check_overlap(pts, space)
        render._check_overlap_legacy(pts, space, cutoff)
        pts[-1] = final + [0.25, 0.0, 0.0]
        with pytest.raises(ValueError, match="Overlapping"):
            render._check_overlap(pts, space)
        with pytest.raises(ValueError, match="Overlapping"):
            render._check_overlap_legacy(pts, space, cutoff)


def test_contacts_across_large_vacuum_do_not_construct_a_native_box(mixture):
    table, _ = mixture
    instances = [
        dict(template="hydrogen", atoms=[[1, 1, 0, 0, z], [2, 1, 0.75, 0, z]])
        for z in [0.0, 1e12, 2e12]
    ]
    result = contacts.evaluate(table, dict(instances=instances), "lj")
    assert result["atom_pairs"] == 12
    assert result["minimum_A"] == 1e12
    assert np.isfinite(result["interaction_kcal"])


def test_legacy_overlap_across_distant_slabs_in_a_plane():
    # The large x extent forces a sweep of a plane of identical x positions.
    points = np.zeros((201, 3))
    points[:, 1] = np.arange(len(points))
    points[-1, 0] = 500
    first, other = points[:, 0].argsort()[[0, 180]]
    points[other, 1] = points[first, 1]
    points[other, 2] = 0.25
    space = mp.Box(mp.core.Cell.undefined())
    with pytest.raises(ValueError, match="Overlapping"):
        render._check_overlap_legacy(points, space, np.nextafter(0.25, np.inf))


def test_native_overlap_dispatch_uses_the_same_inclusive_cutoff():
    points = np.zeros((4, 3))

    class NativeBox:
        @staticmethod
        def has_close_pair(x, cutoff):
            assert x is points and cutoff == np.nextafter(0.25, np.inf)
            return True

    with pytest.raises(ValueError, match="Overlapping"):
        render._check_overlap(points, NativeBox())
