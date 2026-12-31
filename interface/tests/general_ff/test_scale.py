"""Run without GPU, corpus, RDKit or trained weights."""

from __future__ import annotations

import gzip
import hashlib
import importlib
from pathlib import Path
from types import SimpleNamespace

import molpy as mp
import numpy as np
import pytest
import torch

import packed


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(packed.__file__).parent / "scaling"))
    return importlib.import_module("large_data"), importlib.import_module("scale_report")


def miniature(large, tmp_path):
    d = large.AllData.__new__(large.AllData)
    d.keys = ("node", "z", "shell_count", "count", "degree", "formal", "equivalent")
    d.sizes = np.array([[2, 1], [2, 1]])
    d.train = np.array([0])
    d.held = np.array([1])
    d.sentinel = 2
    d.prior = {"1": {"slots": 1}}
    d.gram = None
    d.text = {"uid": ["a", "b"]}

    def one(v):
        return dict(
            node=torch.full((2, 24), v, dtype=torch.float64),
            z=torch.tensor([1, 1]),
            shell_count=torch.ones(2, dtype=torch.long),
            count=torch.tensor([2, 2]),
            degree=torch.tensor([1, 1]),
            formal=torch.zeros(2, dtype=torch.float64),
            equivalent=torch.tensor([0, 0]),
            edge=torch.full((1, 6), v, dtype=torch.float64),
            pairs=torch.tensor([[0, 1]]),
            net=torch.tensor([0]),
            n=torch.tensor([2]),
            e=torch.tensor([1]),
            probes=torch.zeros((1, 32, 3), dtype=torch.float64),
        )

    d.data = {}
    first, second = one(1), one(2)
    for k, t in first.items():
        ghost = torch.zeros_like(t[:1])
        if k in ("count", "degree", "shell_count"):
            ghost.fill_(1)
        d.data[k] = torch.cat((t, second[k], ghost))
    d.data["const"] = torch.zeros(3, dtype=torch.float64)
    d.data["dipole"] = torch.zeros((3, 3), dtype=torch.float64)
    third = one(3)
    for k in large.DISCRETE:
        third[k] = third[k].half()
    path = tmp_path / "train-0000.pt"
    torch.save(dict(uid=["c"], **third), path)
    book = dict(count=1, atoms=2, edges=1, blocks={path.name: packed.sha(path)}, shard=1)
    part = (tmp_path, book, hashlib.sha256(b"c\n").hexdigest())
    return d, part


def test_resident_mixed_batch(api, tmp_path):
    large, _ = api
    d, part = miniature(large, tmp_path)
    d.append([part], "cpu")
    assert d.train.tolist() == [0, 2]
    assert d.held.tolist() == [1]
    assert d.sentinel == 3
    assert d.text["uid"] == ["a", "b", "c"]
    b = d.batch(d.indices([2, 0], 4), (7, 6))
    for k in large.DISCRETE:
        assert d.data[k].dtype == torch.float16
        assert d.sample(2)[k].dtype == b[k].dtype == torch.float64
    assert b["node"][:, 0].tolist() == [3, 3, 1, 1, 0, 0, 0]
    assert b["edge"][:, 0].tolist() == [3, 1, 0, 0, 0, 0]
    assert b["mask"].tolist() == [True] * 4 + [False] * 3
    assert b["pairs"][:2].tolist() == [[0, 1], [2, 3]]
    assert int(b["pairs"][2:].min()) >= 4
    assert "const" not in b and "dipole" not in b


@pytest.mark.parametrize("corruption", ["order", "hash", "shell", "dtype", "parent", "rows"])
def test_resident_rejects_corruption(api, tmp_path, corruption):
    large, _ = api
    d, (folder, book, order) = miniature(large, tmp_path)
    path = folder / "train-0000.pt"
    if corruption == "order":
        order = "wrong"
    elif corruption == "hash":
        path.write_bytes(b"untrusted")
    elif corruption == "parent":
        d.data["node"][0, 0] = 1.23456789
    elif corruption == "rows":
        book["atoms"] = 3
    else:
        block = torch.load(path, map_location="cpu", weights_only=True)
        if corruption == "shell":
            block["shell_count"][1] = 2
        else:
            block["edge"] = block["edge"].float()
        torch.save(block, path)
        book["blocks"][path.name] = packed.sha(path)
    with pytest.raises(ValueError):
        d.append([(folder, book, order)], "cpu")


def test_registration_requires_both_upper_bounds_below_zero(api):
    _, stats = api
    pair = dict(mean=[-1, -2, -1], upper=[-0.1, 0.0, -2], lower=[-1, -2, -3], replicates=4096)
    data = {"all": dict(molecules=192, paired={"b5all_body-minus-b5x_body": pair})}
    assert stats.primary(data)["preferred"] == "b5x"
    pair["upper"][1] = -1e-10
    assert stats.primary(data)["both"]
    pair["upper"][0] = 1e-10
    assert not stats.primary(data)["both"]
    data["all"]["molecules"] = 191
    with pytest.raises(ValueError):
        stats.primary(data)


def test_diagnostic_scaffold_is_unique(api):
    _, stats = api
    row = dict(group="group", net=1, band="small")
    with pytest.raises(ValueError, match="scaffold"):
        stats.aggregate([row, row])


def test_static_qm_reconstruction(api):
    _, stats = api
    check = importlib.import_module("verify_scale")
    x = np.array([[0, 0, 0], [1, 0, 0]], float)
    q = np.array([0.42, -0.42])
    rng = np.random.default_rng(73)
    grid = {s: rng.normal(size=(10, 3)) for s in ("1.0", "1.2", "1.6", "2.0")}
    ref = {s: rng.normal(size=10) for s in grid}
    ref["dipole"] = rng.normal(size=3)
    observed = check.point_scores(x, q, grid, ref)
    expected = stats.score(
        stats.tensor(q),
        None,
        stats.tensor(x),
        {k: stats.tensor(v) for k, v in grid.items()},
        ref,
        None,
    )
    np.testing.assert_allclose(observed, expected, atol=1e-10, rtol=0)


def test_paired_aggregation_independent_implementation(api):
    _, stats = api
    check = importlib.import_module("verify_scale")
    rng = np.random.default_rng(137)
    rows = []
    labels = ["mbis"] + [a + "_" + m for a in stats.ARMS for m in stats.METHODS]
    for i in range(24):
        row = dict(
            group=f"group-{i}",
            net=i % 3 - 1,
            band="medium" if i % 2 else "small",
            scores={k: rng.uniform(0, 2, 5).tolist() for k in labels},
        )
        rows.append(row)
    report = stats.aggregate(rows)
    result = check.summarize(rows, report, bands=True)
    assert result["values"] == 12 * 7 * 4 * 5
    report["positive"]["metrics"]["b5all_body"]["mean"][0] += 1e-4
    with pytest.raises(AssertionError):
        check.summarize(rows, report, bands=True)


@pytest.fixture
def bulk(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    return importlib.import_module("bulk_input"), importlib.import_module("bulk_md")


def test_periodic_rigid_recovery_and_order(bulk):
    pack, _ = bulk
    x = np.array([[0, 0, 0], [1.23, 0, 0], [0, 0.93, 0], [0, 0, 1.07]])
    rot = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    y = x @ rot + [43.8, 0.3, 43.5]
    observed, diff = pack.align(x, y % pack.BOX)
    np.testing.assert_allclose(observed, y, rtol=0, atol=1e-12)
    assert diff < 1e-12
    for broken in (y[[0, 1, 3, 2]], y * [1, 1, -1]):
        with pytest.raises(ValueError, match="Atom order"):
            pack.align(x, broken % pack.BOX)


def test_periodic_replace_only_geometry(bulk):
    pack, _ = bulk
    text = """Two bonded sites

2 atoms
1 bonds
2 atom types
1 bond types

-50 50 xlo xhi
-50 50 ylo yhi
-50 50 zlo zhi

Masses

1 1.008
2 12.01

Atoms # full

1 3 2 -0.1 1 1 1
2 3 1 0.1 2 2 2

Bonds

1 1 1 2
"""
    xyz = np.array([[3, 4, 5], [8, 9, 10]])
    new = pack.replace_xyz(text, xyz)
    np.testing.assert_array_equal(pack.atoms(new, 2)[:, :4], pack.atoms(text, 2)[:, :4])
    np.testing.assert_array_equal(pack.atoms(new, 2)[:, 4:], xyz)
    result = mp.io.read_lammps_data(new.encode(), atom_style="full")
    assert result.box.approx_eq(mp.Box.cube(44.0), 0.0)
    np.testing.assert_array_equal(result["atoms"]["mass"], [12.01, 1.008])
    assert result["bonds"].n_rows == 1
    assert tuple(int(result["bonds"][k][0]) for k in ("type_id", "atomi", "atomj")) == (1, 0, 1)
    for bad in (
        text.replace("xlo", "wrong"),
        text.replace("2 3 1", "3 3 1"),
        text.replace("1 1 1 2", "1 1 1 9"),
    ):
        with pytest.raises((ValueError, OSError)):
            pack.replace_xyz(bad, xyz)
    for invalid in (xyz[:1], xyz + np.inf, xyz[:, :2]):
        with pytest.raises(ValueError):
            pack.replace_xyz(text, invalid)


@pytest.mark.parametrize("outcome", ["ok", "engine_error", "bad_energy"])
def test_scale_replay_leaves_inputs_and_no_temporary_outputs(tmp_path, monkeypatch, outcome):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    scale = importlib.import_module("scale_check")
    names = {"system.in", "system.in.init", "system.in.settings", "system.data"}
    for name in names:
        (tmp_path / name).write_text(name)
    (tmp_path / "trajectory.dump").write_bytes(b"previous")
    work = []

    def run(command, *, cwd, **options):
        work.append(cwd)
        assert cwd != tmp_path and {p.name for p in cwd.iterdir()} == names
        (cwd / "trajectory.dump").write_bytes(b"new")
        if outcome == "engine_error":
            raise OSError("engine error")

    energy = np.arange(6.0)
    if outcome == "bad_energy":
        energy[-1] = np.nan
    log = SimpleNamespace(runs=[None, SimpleNamespace(thermo={"PotEng": energy})])
    monkeypatch.setattr(scale.subprocess, "run", run)
    monkeypatch.setattr(scale, "read_frames", lambda path, atoms: path.read_bytes())
    monkeypatch.setattr(mp.io, "read_lammps_log", lambda path: log)
    if outcome == "ok":
        values, result = scale.simulate(tmp_path, "lmp", 39)
        assert values == b"new"
        np.testing.assert_array_equal(result, energy)
    else:
        with pytest.raises(OSError if outcome == "engine_error" else ValueError):
            scale.simulate(tmp_path, "lmp", 39)
    assert len(work) == 1 and not work[0].exists()
    assert (tmp_path / "trajectory.dump").read_bytes() == b"previous"


def test_bulk_engine_log_rejects_nonfinite_or_missing(bulk):
    _, md = bulk
    header = ["Step", "PotEng"]
    good = "Step PotEng\n0 -0.1\n10 -0.2\nLoop time\nStep PotEng\n10 -0.2\n20 -0.3\n"
    a, b = md.series(good, header)
    np.testing.assert_array_equal(a[-1], b[0])
    for bad in ("", "Step PotEng", good.replace("-0.3", "inf"), good.replace("-0.1", "nan")):
        with pytest.raises(ValueError):
            md.series(bad, header)


def test_bulk_trajectory_rejects_charge_edit_or_lost_frame(bulk, tmp_path, monkeypatch):
    _, md = bulk
    monkeypatch.setattr(md, "N", 2)
    monkeypatch.setattr(md, "STEPS", 1000)
    rows = np.array([[1, 1, 3, 0.1], [2, 1, 4, -0.1]])
    frames = [
        f"ITEM: TIMESTEP\n{s}\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n"
        "0 1\n0 1\n0 1\nITEM: ATOMS id mol type q xu yu zu\n1 1 3 0.1 0 0 0\n2 1 4 -0.1 0 0 1\n"
        for s in (0, 1000, 2000)
    ]
    dest = tmp_path / "trajectory.dump"
    text = "".join(frames)
    dest.write_text(text)
    assert md.trajectory(tmp_path, rows)["max_charge_change"] == 0
    for bad in (text.replace("3 0.1", "3 0.11", 1), frames[0] + frames[2], text + frames[2]):
        dest.write_text(bad)
        with pytest.raises(ValueError):
            md.trajectory(tmp_path, rows)


def test_coverage_slices_and_tails(api):
    coverage = importlib.import_module("coverage_report")
    fields = ["mbis", "b5x_body", "b5all_body"]
    meta = dict(fields=fields, tags=["historic", "other0"])
    columns = {
        "uid": np.array([b"a", b"b", b"c", b"d"]),
        "net": np.array([0, 1, -1, 2]),
        "tag": np.array([0, 0, 1, 1]),
        "qm": np.array([False, False, True, False]),
        "group": np.array([b"x", b"y", b"z", b"z"]),
        "n": np.array([18, 19, 34, 35]),
        "elements": np.array([1, 33, 2049, 1]),
        "q_rmse": np.ones((4, 2)),
        "scores": np.ones((4, 3, 3)),
    }
    data = np.empty(4, dtype=[(k, v.dtype, v.shape[1:]) for k, v in columns.items()])
    for k, v in columns.items():
        data[k] = v
    data["scores"][:, 2, 0] = [0.3, 0.4, 1.1, 2.2]
    data["scores"][1, 1, 0] = 0.25
    groups = coverage.aggregate(meta, data)
    assert groups["all"]["scaffolds"] == 3
    assert groups["all"]["fraction_better"] == [0.25, 0.0, 0.5, 0.0]
    assert groups["all"]["paired"]["mean"][0] == pytest.approx(0.1875)
    assert groups["medium"]["molecules"] == 2
    assert groups["multivalent"]["molecules"] == 1
    assert groups["with_I"]["molecules"] == groups["with_F"]["molecules"] == 1
    assert groups["outside_qm"]["molecules"] == 3
    assert groups["historic"]["scaffolds"] == 2
    tails = coverage.failures(meta, data)
    assert tails["esp"][0]["uid"] == "d"
    assert tails["esp_regression"][1]["uid"] == "b"
    assert tails["esp"][1]["elements"] == ["H", "I"]


def test_coverage_input_id_validation(api, tmp_path):

    reader = importlib.import_module("coverage_scores")
    part = tmp_path / "part.tsv.gz"
    row = "f" * 32 + "\t[C:1]\t" + "a" * 64 + "\t1\t1\t0\tother0\t1\n"
    with gzip.open(part, "wt") as f:
        f.write(row)
    [(item, tag, qm)] = reader.items(part, 5)
    assert (item[0], item[4:], reader.TAGS[tag], qm) == (5, [1, 1, 0], "other0", True)
    with gzip.open(part, "wt") as f:
        f.write(row[1:])
    with pytest.raises(ValueError, match="UUID"):
        list(reader.items(part, 5))


def test_stalled_relax_requires_matching_restart_and_force_tolerance(bulk, tmp_path):
    restart = importlib.import_module("bulk_restart")
    atoms = np.array([[1.0, 1.0, 1.0, 0.5], [2.0, 1.0, 2.0, -0.5]])
    dump = tmp_path / "minimized.dump"

    def write(vector):
        dump.write_text(
            "ITEM: TIMESTEP\n24\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n"
            "0 44\n0 44\n0 44\nITEM: ATOMS id mol type q fx fy fz\n"
            + f"1 1 1 {atoms[0, 3]} "
            + " ".join(map(str, vector))
            + "\n"
            + "2 1 2 -0.5 0 0 0\n"
        )

    def stage(start, end, first, last, reason):
        return (
            f"Step PotEng Fnorm Fmax\n{start} {first} 1 1\n{end} {last} 0.3 0.1\n"
            f"Stopping criterion = {reason}\n"
        )

    fire = stage(0, 9, 11, 3, "max iterations")
    cg = stage(9, 24, 3, 1, "linesearch alpha is zero")
    last = stage(0, 12, 1, 0.9, "force tolerance")
    write([0.1, 0, 0])
    with pytest.raises(ValueError, match="threshold"):
        restart.relaxed(tmp_path, fire + cg, atoms)
    ok = restart.relaxed(tmp_path, fire + cg, atoms, polish=last)
    assert ok["iterations"] == 36 and ok["polish_iterations"] == 12
    assert ok["cg_iterations"] == 15 and ok["stopping"] == "force tolerance"
    assert ok["pe"] == [11, 0.9]
    direct = fire + cg.replace("linesearch alpha is zero", "force tolerance")
    assert restart.relaxed(tmp_path, direct, atoms)["polish_iterations"] == 0
    with pytest.raises(ValueError, match="requires a stalled CG"):
        restart.relaxed(tmp_path, direct, atoms, polish=last)
    with pytest.raises(ValueError, match="energy changed"):
        restart.relaxed(tmp_path, fire + cg, atoms, polish=stage(0, 2, 2, 1, "force tolerance"))
    write([0.15, 0.15, 0])
    with pytest.raises(ValueError, match="threshold"):
        restart.relaxed(tmp_path, fire + cg, atoms, polish=last)
    write([0.1, 0, 0])
    atoms[0, 3] -= 0.01
    with pytest.raises(AssertionError):
        restart.relaxed(tmp_path, fire + cg, atoms, polish=last)
