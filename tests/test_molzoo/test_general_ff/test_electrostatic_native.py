"""Native electrostatic files built from synthetic, weight-independent site tables."""

from copy import deepcopy
from itertools import product

import molpy as mp
import numpy as np
import pytest

from molzoo.general_ff import chemistry
from molzoo.general_ff.electrostatics import MODES, Mode, native, tables, topology

QUAD = Mode("physical", 2)
WATER = np.array([[0, 0, 0], [0.957, 0, 0], [-0.239, 0.927, 0]])


def pose(label, z, xyz):
    pairs = zip(z, xyz.tolist(), strict=True)
    return dict(template=label, atoms=[[i, k, *p] for i, (k, p) in enumerate(pairs, 1)])


def dimer(mode=QUAD, smiles="O", xyz=None):
    mapped = chemistry.explicit_smiles(smiles)
    graphs = topology.prepare({"templates": {"a": mapped, "b": mapped}}, (mode,))
    key, src = next(iter(graphs.sources.items()))
    assert isinstance(src.molecule, mp.Atomistic)
    site = topology.SiteGraph.create(graphs, src, mode.rank > 0)
    z = site.z.tolist()
    scale = 0.13 if mode.variant == "effective" else 0.1
    charge = scale * (site.z - np.mean(site.z))
    row = dict(z=z, q=charge.tolist(), bonds=site.features["pairs"].tolist())
    if mode.rank:
        width = 2 if mode.rank == 1 else 5
        row["coeff"] = [[0.11, -0.22, 0.33, -0.44, 0.55][:width] for _ in z]
        row["recipe"] = site.recipe.tolist()
    book = dict(tables.header(graphs, mode, graphs.elements), permanent={key: row}, response={})
    if mode.responsive:
        values = np.arange(1, 8, dtype=float) / 10
        if mode.motion == "local":
            values[4:] = 0.0
        book["response"][key] = dict(
            sites=[values.tolist() for _ in z],
            lengths=np.linspace(1.0, 1.4, len(row["bonds"])).tolist(),
            cosines=np.linspace(-0.9, 0.2, src.molecule.topology().n_angles).tolist(),
        )
    if xyz is None:
        xyz = WATER if smiles == "O" else chemistry.coordinates(src.molecule, 140)
    instances = [pose("a", z, xyz), pose("b", z, xyz + [7.0, 1.0, 0.0])]
    return book, {"steps": 0, "instances": instances}


@pytest.mark.parametrize("mode", MODES, ids=lambda mode: mode.key)
def test_modes_are_static_and_map_ordered(mode):
    book, request = dimer(mode)
    snapshot = deepcopy(book)
    files = tables.render(book, request)
    request["instances"][1]["atoms"].reverse()
    assert native.render(book, request) == files
    assert "exclude molecule/intra all" in files["system.in"]
    assert "run 0\n" in files["system.in"]
    assert "polar/rspace" not in files["system.in"]
    assert "MNXdeform" not in files["system.data"]
    style = "amoeba" if mode.rank else "full"
    frame = mp.io.read_lammps_data(files["system.data"].encode(), atom_style=style)
    np.testing.assert_array_equal(frame.coords, np.vstack((WATER, WATER + [7, 1, 0])))
    np.testing.assert_array_equal(frame["atoms"]["mol_id"], [1, 1, 1, 2, 2, 2])
    q = next(iter(book["permanent"].values()))["q"]
    if not mode.rank:
        assert set(files) == {"system.in", "system.data"}
        assert "coul/cut 24.0" in files["system.in"]
        np.testing.assert_array_equal(frame["atoms"]["charge"], q * 2)
    else:
        np.testing.assert_array_equal(frame["atoms"]["charge"], np.zeros(6))
        assert "mpole/rspace" in files["system.in"]
        assert files["system.key"] == "cutoff 24\ntaper 22\n"
        doc = mp.io.lammps.TinkerMultipoles.read(mp.io.Text(files["system.prm"]))
        assert [doc[i].charge for i in doc.type_ids] == q * 2
        assert doc[1].axes == [-2, -3] and doc[4].axes == [-5, -6]
        if mode.rank == 1:
            assert not np.any([doc[i].quadrupole for i in doc.type_ids])
    if mode.responsive:
        active = tables.render(book, request, on=True)
        assert active["system.prm"] == files["system.prm"]
        assert "mpole/mnx129" in active["system.in"]
        assert "MNXdeform" in active["system.data"]
    else:
        with pytest.raises(ValueError, match="motion"):
            native.render(book, request, on=True)
    assert book == snapshot


@pytest.mark.parametrize("smiles", ["C", "O", "O=C=O", "FB(F)F", "CN"])
def test_all_supported_local_frames_match_molpy_masks(smiles):
    book, request = dimer(smiles=smiles)
    row = next(iter(book["permanent"].values()))
    files = tables.render(book, request)
    doc = mp.io.lammps.TinkerMultipoles.read(mp.io.Text(files["system.prm"]))
    x = np.asarray([a[2:] for a in request["instances"][0]["atoms"]])
    frames = mp.ff.charge.MultipoleFrames
    _, masks = frames(np.asarray(row["recipe"])).basis(x)
    # Reconstruct the expected moments in the *local* coordinate basis, using
    # MolPy's symmetry masks independently of the native Tinker axis encoding.
    identity = np.repeat(np.eye(3)[None], len(x), axis=0)
    expected = mp.ff.charge.AtomicMultipoles.from_local(np.array(row["coeff"]), identity, masks)
    labels = {frames.PAIR: "pair", frames.LINE: "line", frames.NORMAL: "normal"}
    for i, (kind, *refs) in enumerate(row["recipe"]):
        for first in [1, 1 + len(x)]:
            moment = doc[first + i]
            ref_ids = [first + j for j in refs if j != i]
            if kind == frames.BISECT:
                ref_ids = [-j for j in ref_ids]
            assert moment.axes == ref_ids
            assert moment.keyword == (
                "multipole-mnx-" + labels[kind] if kind in labels else "multipole"
            )
            np.testing.assert_allclose(moment.dipole, expected.dipoles[i], atol=1e-15)
            np.testing.assert_allclose(moment.quadrupole, expected.quadrupoles[i], atol=1e-15)


def test_deformation_separates_ids_and_preserves_all_15_cosines(monkeypatch):
    # A six-coordinate center fills all 39 columns, including both cosine sections.
    xyz = np.vstack((np.zeros(3), np.eye(3) * 1.56, -np.eye(3) * 1.56))
    book, request = dimer(Mode("shared", 2, "all"), "S(F)(F)(F)(F)(F)F", xyz)
    original = chemistry.mapped_mol
    calls = []

    def count(smiles):
        calls.append(smiles)
        return original(smiles)

    monkeypatch.setattr(chemistry, "mapped_mol", count)
    with monkeypatch.context() as check:
        check.setattr(mp.io, "read_lammps_data", lambda *a, **k: pytest.fail("Intermediate deck"))
        files = tables.render(book, request, on=True)
    assert len(calls) == 1
    sections = {
        name: [f"col_{i + start}" for i in range(n)]
        for name, start, n in [
            ("MNXdeform", 0, 12),
            ("MNXbonds", 12, 12),
            ("MNXcosA", 24, 8),
            ("MNXcosB", 32, 7),
        ]
    }
    frame = mp.io.read_lammps_data(
        files["system.data"].encode(), atom_style="amoeba", atom_sections=sections
    )
    payload = np.column_stack([frame["atoms"][f"col_{i}"] for i in range(39)])
    assert payload.shape == (14, 39)
    np.testing.assert_array_equal(payload[:, 0], 129)
    np.testing.assert_array_equal(payload[:, 1], np.arange(1, 15))
    np.testing.assert_array_equal(payload[:, 2], np.repeat([1, 2], 7))
    correction = next(iter(book["response"].values()))
    for start in (0, 7):
        rows = payload[start : start + 7]
        np.testing.assert_array_equal(rows[:, 3], [6, 1, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(rows[:, 5:12], correction["sites"])
        np.testing.assert_array_equal(rows[0, 12:18], start + np.arange(2, 8))
        np.testing.assert_array_equal(rows[0, 18:24], correction["lengths"])
        np.testing.assert_array_equal(rows[0, 24:39], correction["cosines"])
        np.testing.assert_array_equal(rows[1:, 12], start + 1)
        assert not np.any(rows[1:, 13:18])


@pytest.mark.parametrize(
    "problem",
    ["steps", "count", "template", "map", "element", "boolean", "nan", "units", "axis", "size"],
)
def test_reject_invalid_second_instance(problem):
    book, request = dimer()
    item = request["instances"][-1]
    atoms = item["atoms"]
    if problem == "steps":
        request["steps"] = False
    elif problem == "count":
        request["instances"].pop()
    elif problem == "template":
        item["template"] = "absent"
    elif problem == "map":
        atoms[1][0] = 1
    elif problem == "element":
        atoms[0][1] = 7
    elif problem == "boolean":
        atoms[0][3] = True
    elif problem == "nan":
        atoms[2][3] = float("nan")
    elif problem == "units":
        for atom in atoms:
            atom[2:] = [v / 10 for v in atom[2:]]
    elif problem == "axis":
        atoms[2][2:] = [7.0 - 0.957, 1.0, 0.0]
    elif problem == "size":
        # Each Cartesian extent is <22 Å, but the diagonal exceeds 22 Å.
        item.update(pose("b", [8, 1, 1], WATER + [18, 18, 0]))
    with pytest.raises(ValueError):
        tables.render(book, request)


def test_stereo_survives_map_permutation_but_rejects_mirror():
    book, request = dimer(smiles="F[C@@](Cl)(Br)I")
    first = tables.render(book, request)
    atoms = request["instances"][1]["atoms"]
    atoms.reverse()
    assert first == tables.render(book, request)
    for atom in atoms:
        atom[2] = 14 - atom[2]
    with pytest.raises(ValueError, match="stereo"):
        tables.render(book, request)


def test_intermolecular_boundary_between_distance_blocks():
    h2 = np.array([[0.0, 0.0, 0.0], [0.75, 0, 0]])
    book, _ = dimer(Mode(), "[H][H]", h2)
    grid = np.array(list(product(range(4), repeat=3))) * 3.5
    instances = [pose("a", [1, 1], h2 + offset) for offset in grid]
    instances.append(pose("b", [1, 1], h2 + [0, 0, -1.81]))
    request = dict(steps=0, instances=instances)
    assert "130 atoms" in tables.render(book, request)["system.data"]
    instances[-1] = pose("b", [1, 1], h2 + [0, 0, -1.8])
    with pytest.raises(ValueError, match="1.8"):
        tables.render(book, request)
