"""MolPy preprocessing and data admission tests using small analytic examples."""

from __future__ import annotations

import hashlib
import importlib
import json
from collections import Counter
from pathlib import Path

import h5py
import molpy as mp
import numpy as np
import pytest
import torch

import axes
import chemistry
import packed
import scaffold_registry as registry
from mbis import ChargeMismatch, MbisRecord


@pytest.fixture
def api(monkeypatch):
    root = Path(packed.__file__).parent
    for child in ("scaling", "routed", "interactions", "amoeba", "penetration", "medium", ""):
        monkeypatch.syspath_prepend(str(root / child))
    monkeypatch.syspath_prepend(str(root / "transfer"))
    return importlib.import_module


WATER = "[H:2][O:1][H:3]"


def test_export_screen_counts_molecules_and_shared_atom_maps(api):
    count = api("connectivity_audit.training").count_findings
    findings = Counter()
    count(findings, [])
    count(
        findings,
        [
            {"kind": "long_bond", "maps": [1, 2]},
            {"kind": "long_bond", "maps": [3, 4]},
            {"kind": "short_contact", "maps": [2, 5]},
            {"kind": "short_contact", "maps": [5, 3]},
            {"kind": "stereo", "reason": "inverted"},
        ],
    )
    count(
        findings,
        [
            {"kind": "short_bond", "maps": [1, 2]},
            {"kind": "long_bond", "maps": [1, 3]},
            {"kind": "short_contact", "maps": [2, 4]},
        ],
    )
    assert findings == Counter(
        total=3,
        flagged=2,
        long_bond=2,
        short_bond=1,
        short_contact=2,
        stereo=1,
        shared_atom=1,
    )


def test_multiframe_draw_excludes_mixed_and_merged_scaffolds(api, monkeypatch, tmp_path):
    train = api("multiframe.training_samples")
    seal = api("multiframe.seal")
    water = chemistry.group_key(chemistry.mapped_mol(WATER))
    keys = [str(i) * 64 for i in range(1, 7)]
    mapped = [
        ("e" * 64, registry.FIT | registry.HELD),
        (water, registry.FIT),
        (water, registry.FIT),
        ("f" * 64, registry.FIT),
        ("a" * 64, registry.RESERVED),
        ("d" * 64, registry.FIT),
    ]
    raw = b"".join(
        bytes.fromhex(key + native) + bytes([mask])
        for key, (native, mask) in zip(keys, mapped, strict=True)
    )
    path = tmp_path / registry.NAME
    path.write_bytes(raw)
    idx = registry.Registry(path, hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(registry, "registry", lambda: idx)

    def row(i):
        return (i, f"id{i}", keys[i], 1, i, 24, 23)

    pools = {-1: [row(1), row(0)], 0: [row(2), row(3)], 1: [row(4), row(5)]}
    chosen = train.choose(pools, 1)
    assert list(chosen) == ["id1", "id3", "id5"]
    assert chosen["id1"][0] == keys[1]
    with pytest.raises(ValueError):
        train.choose(pools, 2)
    good = dict(smiles=WATER, group=keys[1])
    seal.check_scaffolds([good], "train")
    with pytest.raises(ValueError, match="Ineligible"):
        seal.check_scaffolds([good], "confirm")
    with pytest.raises(ValueError, match="duplicated"):
        seal.check_scaffolds([good, dict(good, group=keys[2])], "train")
    with pytest.raises(ValueError, match="disagrees"):
        seal.check_scaffolds([dict(good, group=keys[3])], "train")


def test_native_rebuild_audits_every_shard_before_packing(api, tmp_path):
    rebuild = api("scaling.rebuild")
    root = tmp_path / "new run"
    jobs = list(rebuild.commands(root, tmp_path / "rt", tmp_path / "indices", 7))
    names = [Path(job[0]).name for job in jobs]
    assert names[:2] == ["prepare.py", "check_split.py"]
    assert names.index("seal_splits.py") < names.index("audit_charges.py")
    assert names.index("audit_charges.py") < names.index("prepare_eligible.py")
    assert names[-1] == "seal_training.py"
    assert not any("--replay" in job for job in jobs)
    audit = jobs[names.index("audit_charges.py")]
    assert list(map(int, audit[3:11])) == list(range(8))
    packing = [job for job in jobs if Path(job[0]).name == "prepare_eligible.py"]
    assert [int(job[2]) for job in packing] == list(range(1, 8))
    for job in packing:
        assert Path(job[3]) == root / "source" / f"mbis-{job[2]}"
        assert list(map(str, job[-2:])) == ["--workers", "7"]
    assert not root.exists()


def test_native_rebuild_does_not_write_into_a_previous_run(api, tmp_path):
    rebuild = api("scaling.rebuild")
    dest = tmp_path / "sealed"
    dest.mkdir()
    (dest / "training.json").write_bytes(b"original")
    link = tmp_path / "link"
    link.symlink_to(dest)
    for out in (dest, link):
        with pytest.raises(FileExistsError):
            rebuild.stage(out, tmp_path, tmp_path, tmp_path)
    fresh = tmp_path / "new"
    with pytest.raises(FileNotFoundError):
        rebuild.stage(fresh, tmp_path, tmp_path, tmp_path)
    assert not fresh.exists()
    assert list(dest.iterdir()) == [dest / "training.json"]
    assert (dest / "training.json").read_bytes() == b"original"


@pytest.mark.parametrize("outcome", ["success", "mismatch", "interrupt"])
def test_disposable_rebuild_cleans_only_its_own_outputs(api, tmp_path, monkeypatch, outcome):
    rebuild = api("scaling.rebuild")
    source = tmp_path / "original"
    source.mkdir()
    marker = source / "source.json"
    marker.write_bytes(b"protected")
    monkeypatch.setattr(rebuild.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("MOLNEX_SCAFFOLD_INDEX", str(marker))
    monkeypatch.setattr(registry, "INDEX", packed.sha(marker))
    monkeypatch.setattr(rebuild, "TRAINING", packed.sha(marker))
    roots = []

    def stage(root, runtime, data, indices):
        roots.append(root)
        root.mkdir()
        (root / "source").symlink_to(data, target_is_directory=True)
        (root / "training.json").write_bytes(b"wrong" if outcome == "mismatch" else b"protected")
        if outcome == "interrupt":
            raise KeyboardInterrupt

    monkeypatch.setattr(rebuild, "stage", stage)
    monkeypatch.setattr(rebuild, "commands", lambda *args: ())
    args = ["--verify-only", "--runtime", str(tmp_path), "--source", str(source)]
    if outcome == "success":
        rebuild.main(args)
    else:
        with pytest.raises(ValueError if outcome == "mismatch" else KeyboardInterrupt):
            rebuild.main(args)
    assert len(roots) == 1 and not roots[0].parent.exists()
    assert list(tmp_path.iterdir()) == [source]
    assert marker.read_bytes() == b"protected"


def test_training_path_and_disposable_rebuild_are_exclusive(api, tmp_path, monkeypatch):
    rebuild = api("scaling.rebuild")
    args = ["--runtime", str(tmp_path)]
    root = tmp_path / "training"

    def keep(path, options):
        assert path == root and not options.verify_only
        path.mkdir()
        (path / "checkpoint").write_bytes(b"keep")

    monkeypatch.setattr(rebuild, "rebuild", keep)
    rebuild.main([str(root), *args])
    for extra in ([], [str(root), "--verify-only"], ["--verify-only", str(root)]):
        with pytest.raises(SystemExit) as err:
            rebuild.main([*args, *extra])
        assert err.value.code == 2
    assert (root / "checkpoint").read_bytes() == b"keep"


def test_rebuild_checks_base_dipoles_before_recovery(api, tmp_path, monkeypatch):
    rebuild = api("scaling.rebuild")
    folder = tmp_path / "qm"
    folder.mkdir()
    panel = folder / "panel.json"
    panel.write_text(json.dumps({"records": [{"uid": "water"}]}))
    monkeypatch.setattr(rebuild, "PANEL", packed.sha(panel))
    base = folder / "water_base.npz"
    np.savez(base, dipole=np.array([0.0, 0.2, 0.0]), panel_hash=rebuild.PANEL)
    report = tmp_path / "qm_report.json"
    refs = {"water_base": packed.sha(base), "water_alt": "unneeded"}
    report.write_text(json.dumps({"panel": rebuild.PANEL, "references": refs}))
    monkeypatch.setattr(rebuild, "QM_REPORT", packed.sha(report))
    assert rebuild.calibration_inputs(tmp_path) == [base]
    original = base.read_bytes()
    base.write_bytes(b"wrong dipole")
    with pytest.raises(ValueError, match="water_base"):
        rebuild.calibration_inputs(tmp_path)
    base.write_bytes(original)
    base.unlink()
    with pytest.raises(FileNotFoundError):
        rebuild.calibration_inputs(tmp_path)


def test_inequivalent_carbon_references_follow_connectivity_under_renumbering():
    mol = mp.perceive.add_hydrogens(chemistry.read_graph("CCCO"))
    order = np.arange(mol.n_atoms)[::-1]
    rev = chemistry.reorder(mol, order.tolist())

    def references(m):
        f = chemistry.features(m)
        recipe = axes.recipes(m.atomic_numbers(), f["pairs"], f["equivalent"], f["node"])
        return f["equivalent"], recipe

    rank, recipe = references(mol)
    other_rank, other_recipe = references(rev)
    np.testing.assert_array_equal(other_rank, rank[order])
    assert rank[2] > rank[0]
    assert recipe[1, :3].tolist() == [axes.ZX, 2, 0]
    np.testing.assert_array_equal(order[other_recipe[order[1], 1:3]], recipe[1, 1:3])


def test_exporters_agree_on_mixed_four_and_five_shell_sites(api):
    z = np.array([35, 53, 1])
    q = np.array([0.25, -0.5, 0.25])
    pop = np.array([[2, 8, 18, 6.75, 0], [2, 8, 18, 18, 7.5], [0.75, 0, 0, 0, 0]])
    width = np.array([[64, 24, 10, 1.26, 1], [90, 40, 15, 6, 1.49], [2.01, 1, 1, 1, 1]])
    raw = dict(
        charge=torch.from_numpy(q),
        shell_population=torch.from_numpy(pop),
        shell_inverse_width=torch.from_numpy(width),
        valence=torch.tensor([6.75, 7.5, 0.75], dtype=torch.float64),
    )
    table = api("penetration.penetration_sites").compact(z, q, pop, width)
    core, grid = api("native_tables.inference").density(z, raw)
    cloud = api("medium.assess").cloud(z, raw)
    np.testing.assert_array_equal(table["core"], [7.0, 7.0, 1.0])
    np.testing.assert_array_equal(table["grid"], [1.25, 1.5, 2.0])
    np.testing.assert_array_equal(table["pop"][0], [6.75, 18.0, 8.0, 2.0, 0.0])
    np.testing.assert_array_equal(table["k"][0], [1.26, 10.0, 24.0, 64.0, 64.0])
    np.testing.assert_array_equal(table["pop"][1], [7.5, 18.0, 18.0, 8.0, 2.0])
    np.testing.assert_array_equal(table["k"][2], [2.01] * 5)
    np.testing.assert_array_equal(core, table["core"])
    np.testing.assert_array_equal(grid, table["grid"])
    np.testing.assert_array_equal(core, cloud["core"].numpy())
    np.testing.assert_array_equal(grid, cloud["shell_inverse_width"][:, 0].numpy())
    np.testing.assert_array_equal(core - cloud["shell_population"][:, 0].numpy(), q)


@pytest.mark.parametrize(
    "charge,pop,width",
    [
        (0.1, [2.0, 6.0], [9.0, 2.0]),
        (0.0, [0.0, 8.0], [9.0, 2.0]),
        (8.0, [0.0, 0.0], [9.0, 2.0]),
        (-1.0, [8.0, 1.0], [9.0, 2.0]),
        (0.0, [2.0, 6.0], [9.0, 0.001]),
        (0.0, [2.0, 6.0], [9.0, np.nan]),
    ],
)
def test_invalid_site_cannot_reach_either_export(api, charge, pop, width):
    raw = dict(
        charge=torch.tensor([charge], dtype=torch.float64),
        shell_population=torch.tensor([pop], dtype=torch.float64),
        shell_inverse_width=torch.tensor([width], dtype=torch.float64),
    )
    with pytest.raises(ValueError):
        api("penetration.penetration_sites").compact([8], [charge], [pop], [width])
    with pytest.raises(ValueError):
        api("native_tables.inference").density([8], raw)


def test_lj_labels_cover_all_fitted_types_in_table_order(api):
    vdw = api("bonded_profiles.vdw")
    cases = {
        "O": "O.water H.O H.O",
        "N": "N H.N H.N H.N",
        "S": "S H.S H.S",
        "B": "B H.other H.other H.other",
        "C#N": "C.sp N.sp H.pi",
        "C=O": "C.O O.pi H.pi H.pi",
        "C=S": "C.O S H.pi H.pi",
        "C=N": "C.pi N.pi H.pi H.pi H.N",
        "F": "F H.other",
        "[SiH4]": "Si H.other H.other H.other H.other",
        "P": "P H.other H.other H.other",
        "CS(C)=O": "C S.O C O.pi H.C H.C H.C H.C H.C H.C",
        "COC": "C O C H.C H.C H.C H.C H.C H.C",
        "CO": "C O.H H.C H.C H.C H.O",
        "c1ccncc1": "C.ar C.ar C.ar N.ar C.ar C.ar H.pi H.pi H.pi H.pi H.pi",
        "ClC(Br)I": "Cl C Br I H.C",
    }
    labels = set()
    for text, expected in cases.items():
        mol = mp.perceive.add_hydrogens(chemistry.read_graph(text))
        result = vdw.assign(mol)
        assert result.dtype == np.int64
        assert [vdw.NAMES[k] for k in result] == expected.split()
        assert all(a.get("type") is None for a in mol.atoms)
        labels.update(expected.split())
    assert len(labels) == 28 and labels == set(vdw.NAMES)


@pytest.mark.parametrize("text,row", [("[H]", 0), ("C[H]C", 1), ("[Na+]", 0)])
def test_lj_rejects_uncovered_sites(api, text, row):
    with pytest.raises(ValueError, match=f"atom {row}"):
        api("bonded_profiles.vdw").assign(chemistry.read_graph(text))


@pytest.fixture
def water():
    with h5py.File("water.h5", mode="w", driver="core", backing_store=False) as f:
        f["mapped_isomeric_smiles"] = WATER
        f["atomic_numbers"] = np.array([[8], [1], [1]])
        f["coords"] = np.array([[1.0, 1.0, 0.0], [1.0, 2.0, 0.0], [2.0, 1.0, 0.0]])
        f["parameters"] = np.array([[0, 2.0, 8.0], [0, 6.5, 2.0], [1, 0.75, 1.0], [2, 0.75, 1.0]])
        g = f.create_group("mbis_info")
        g["atomic_charge"] = np.array([[-0.5], [0.25], [0.25]])
        g["atomic_volumes"] = np.array([[12.0], [3.0], [3.0]])
        g["atomic_dipole"] = np.eye(3) / 10
        g["atomic_quadrupole"] = np.tile(np.diag([0.125, 0.125, -0.25]), (3, 1, 1))
        yield f


def test_order_and_electron_signs(water):
    graph = chemistry.mapped_mol(WATER)
    record = MbisRecord(water, WATER, chemistry.numbers(graph), chemistry.net_charge(graph))
    labels = record.labels()
    np.testing.assert_array_equal(labels["z"], [8, 1, 1])
    np.testing.assert_allclose(labels["x"].mean(axis=0), 0.0, atol=2e-16)
    np.testing.assert_array_equal(labels["shell_count"], [2, 1, 1])
    np.testing.assert_array_equal(labels["q"], [-0.5, 0.25, 0.25])
    np.testing.assert_array_equal(labels["mu"], -np.eye(3) / 10)
    np.testing.assert_array_equal(labels["theta"][0], np.diag([-0.125, -0.125, 0.25]))
    np.testing.assert_array_equal(labels["pop"][0], [2.0, 6.5, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(labels["width"][0], [8.0, 2.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(record.reference()["shells"], water["parameters"][:])
    assert record.errors == (0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "field,idx,value",
    [
        ("atomic_numbers", (0, 0), 1),
        ("coords", (1, 1), np.nan),
        ("parameters", (0, 0), 2),
        ("parameters", (1, 1), 6.1),
        ("parameters", (1, 2), -1.0),
        ("mbis_info/atomic_dipole", (1, 1), np.inf),
        ("mbis_info/atomic_quadrupole", (0, 0, 0), 0.25),
        ("mbis_info/atomic_quadrupole", (0, 1, 2), 0.25),
        ("mbis_info/atomic_charge", (0, 0), np.nan),
        ("mbis_info/atomic_volumes", (0, 0), np.inf),
    ],
)
def test_malformed_density_is_never_a_charge_exclusion(water, field, idx, value):
    water[field][idx] = value
    with pytest.raises(ValueError) as err:
        MbisRecord(water, WATER, [8, 1, 1], 0)
    assert not isinstance(err.value, ChargeMismatch)


def test_exclusion_requires_valid_rows_and_a_charge_error(water):
    with pytest.raises(ChargeMismatch) as error:
        MbisRecord(water, WATER, [8, 1, 1], 1)
    assert (error.value.charge, error.value.formal) == (0.0, 1)
    with pytest.raises(ValueError, match="Mapped SMILES"):
        MbisRecord(water, "[H:3][O:1][H:2]", [8, 1, 1], 0)
    del water["mbis_info/atomic_charge"]
    water["mbis_info/atomic_charge"] = np.zeros(3)
    with pytest.raises(ValueError, match="scalar per atom"):
        MbisRecord(water, WATER, [8, 1, 1], 0)


def test_stored_degrees_and_native_graph_match():
    g = chemistry.features(chemistry.mapped_mol(WATER))
    tensors = packed.single_graph(g)
    torch.testing.assert_close(tensors["degree"], torch.tensor([2, 1, 1]))
    torch.testing.assert_close(packed.stored_degrees(tensors["node"]), tensors["degree"])
    tensors["node"][0, 13] = 0.1
    with pytest.raises(ValueError, match="neighbor count"):
        packed.stored_degrees(tensors["node"])
    with pytest.raises(ValueError, match="Duplicate bond"):
        packed.single_graph(dict(g, pairs=np.array([[0, 1], [1, 0]])))


def test_native_and_historical_holdouts_use_different_keys(api, tmp_path, monkeypatch):
    panel = api("scale_panel")
    seal = api("seal_splits")
    historical, mixed = "d" * 64, "e" * 64
    native, ambiguous = "1" * 64, "2" * 64
    payload = bytes.fromhex(historical + native + "02" + mixed + ambiguous + "03")
    path = tmp_path / "index"
    path.write_bytes(payload)
    reg = registry.Registry(path, hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(registry, "registry", lambda: reg)
    assert panel.independent_group(historical, False, set()) == native
    assert panel.independent_group(native, True, set()) == native
    assert panel.independent_group(native, True, {native}) is None
    assert panel.independent_group(ambiguous, True, set()) is None
    assert panel.independent_group(mixed, False, set()) is None
    seal.check_role(ambiguous, "quarantine", set())
    with pytest.raises(ValueError, match="cross partitions"):
        seal.check_role(ambiguous, "train", set())
    with pytest.raises(ValueError, match="cross partitions"):
        seal.check_role(native, "train", set())


def test_native_exclusions_preserve_uuid_order_and_roles(api):
    prepare = api("prepare_all")
    rows = [
        (("z", "s", "p", -1, 2, 1), "train"),
        (("y", "s", "q", 1, 2, 1), "quarantine"),
        (("x", "s", "r", 0, 2, 1), "train"),
        (("w", "s", "t", 1, 2, 1), "held"),
        (("a", "s", "u", 1, 2, 1), "train"),
    ]
    exclusion = dict(uid="x", group="r", formal=0)
    counts = Counter()
    order = hashlib.sha256()
    out = list(prepare.accepted(rows, dict(issues=[exclusion]), counts, order))
    assert [r[0] for r in out] == ["z", "a"]
    assert order.digest() == hashlib.sha256(b"z\na\n").digest()
    assert counts == {"negative": 1, "positive": 1}
    for edit in (
        dict(uid="missing"),
        dict(group="other"),
        dict(formal=1),
        dict(uid="w", group="t", formal=1),
    ):
        audit = dict(issues=[dict(exclusion, **edit)])
        with pytest.raises(ValueError, match="exclusion"):
            list(prepare.accepted(rows, audit, Counter(), hashlib.sha256()))


def test_molpy_local_moments_match_derivative_path(api):
    three = api("three_axis.moments")
    pyramidal = api("pyramidal.geometry")
    x = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.1], [-0.4, 1.0, 0.2], [-0.6, -0.8, 0.1]], dtype=torch.double
    )
    idx = torch.arange(4)[None, :]
    sites = [("NH2", 0, 1, 2, 3)]
    rule = torch.tensor(
        [[axes.ZX, 1, 2, 3], [axes.AXIAL, 0, 1, 1], [axes.PAIR, 0, 1, 3], [axes.NONE, 3, 3, 3]]
    )
    coeff = torch.arange(20, dtype=torch.double).reshape(4, 5) / 12
    orientation, mask = axes.basis(x, rule)
    mu, theta = axes.moments(coeff, orientation, mask)
    live = x.clone().requires_grad_()
    diff_basis, diff_mask = axes.basis(live, rule)
    torch.testing.assert_close(diff_mask, mask)
    torch.testing.assert_close(diff_basis, orientation)
    dmu, dtheta = axes.moments(coeff, diff_basis, diff_mask)
    torch.testing.assert_close(mu, dmu)
    torch.testing.assert_close(theta, dtheta)
    for rec in (
        axes.local_components(mu, theta, orientation, mask),
        axes.local_components(dmu, dtheta, diff_basis, mask),
    ):
        torch.testing.assert_close(rec, coeff * mask)
    for val, ref in zip(three.normals(x, idx), three.normals(live, idx), strict=True):
        torch.testing.assert_close(val, ref)
    torch.testing.assert_close(
        pyramidal.directions(x, sites).vector, pyramidal.directions(live, sites).vector
    )
    (dmu.sum() + dtheta.sum()).backward()
    assert torch.isfinite(live.grad).all() and live.grad.abs().sum() > 0
    x[1] = x[0]
    with pytest.raises(ValueError, match="Coincident THREE"):
        three.normals(x, idx)


def test_native_field_gram_matches_direct_potential(api):
    obs = api("pyramidal.observations")
    x = torch.tensor(
        [[0.0, 0.0, 0.1], [1.0, 0.0, 0.0], [-0.5, 0.8, 0.0], [-0.5, -0.8, 0.0]], dtype=torch.double
    )
    parts = obs.geometry.directions(x, [("NH2", 0, 1, 2, 3)])
    z = x.new_tensor([7, 6, 1, 1])
    pop = z[:, None].clone()
    widths = torch.ones_like(pop) * 2
    mu = torch.zeros_like(x)
    theta = x.new_zeros(4, 3, 3)
    ref = z, pop, widths, mu, theta
    actual = z, pop, widths, parts.apply(mu, x.new_tensor([0.2])), theta
    grams, diff = obs.field_grams(x, ref, actual, parts, True)
    assert diff < 1.0e-10
    for gram in grams:
        v = np.array([1.0, -float(parts.projection.item()) * 0.2])
        assert gram[0][0] > 0 and gram[1][1] > 0
        assert abs(v @ np.array(gram) @ v) < 1.0e-11


def test_split_inventory_is_bound_to_training_seal(api):
    cache = api("medium.cache")
    assert cache.split_shape(cache.NATIVE_TRAINING) == (2168895, 12707, [68079069, 70769225])
    assert cache.split_shape(cache.TRAINING) == (2438720, 14450, [75527775, 78262433])
    with pytest.raises(ValueError, match="Unregistered training"):
        cache.split_shape("0" * 64)


@pytest.mark.parametrize("style", ["internal", "gaff2", "opls-aa"])
def test_bonded_fit_matches_independent_cartesian_derivatives(api, style):
    graph = api("bonded_profiles.graph")
    physics = api("bonded_profiles.physics")
    reference = api("bonded_profiles.reference")
    vdw = api("bonded_profiles.vdw")
    mol = chemistry.mapped_mol(chemistry.explicit_smiles("CC(=O)O"))
    state = np.zeros((mol.n_atoms, 513))
    state[:, 0] = np.linspace(-0.1, 0.1, mol.n_atoms)
    g = graph.build(mol, state, vdw.INITIAL)
    assert min(g.counts) > 0
    x = chemistry.coordinates(mol, 137)
    x = np.stack((x, x + 0.025 * np.cos(np.arange(x.size).reshape(x.shape))))
    profile = physics.PROFILES[style]
    coeff = [g.bond.seed[:, 1], g.angle.seed[:, 1]]
    blocks = [np.column_stack((v, np.sin(v))) for v in coeff]
    blocks.extend((g.proper.seed[:, : profile.orders], g.improper.seed))
    vector = np.concatenate([v.ravel() for v in blocks])
    e, f = physics.evaluate(g, x, vector, profile)
    expected_e, expected_f = reference.derivatives(
        g, x, [torch.from_numpy(v.copy()) for v in blocks], profile
    )
    np.testing.assert_allclose(e, expected_e.detach().numpy(), rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(f, expected_f.detach().numpy(), rtol=1e-11, atol=1e-9)
    de, df = physics.design(g, x, profile)
    _, nonbonded = physics.nonbonded(g, x, profile)
    np.testing.assert_allclose(df @ vector + nonbonded, f, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(
        np.diff(de @ vector), np.diff(e[:, :4].sum(1)), rtol=1e-11, atol=1e-10
    )


def test_frame_admission_uses_centered_torque_and_inclusive_limits(api):
    h = api("bonded_profiles.physics")
    x = np.tile(np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), (4, 1, 1))
    f = np.zeros_like(x)
    f[:, 0, 0] = [3.0, 3.00001, 0.0, 0.0]
    f[:, 1, 1] = [0.0, 0.0, 10.0, 10.0001]
    f[:, 0, 1] = -f[:, 1, 1]
    for y in (x, x + [4.0, -12.0, 7.0]):
        np.testing.assert_array_equal(h.label_quality(y, f), [True, False, True, False])
