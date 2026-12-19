"""Checks for the standalone frozen graph-to-table path. No engine executable needed."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):

    root = Path(__file__).resolve().parents[3]
    src = root / "benchmarks/general_ff"
    if not src.exists():
        src = root / "src"
    for part in ("amoeba", "penetration"):
        monkeypatch.syspath_prepend(str(src / part))
    return importlib.import_module


def test_rigid_water_placements_and_shape_guards(modules):
    examples = modules("native_tables.examples")
    copies = np.array(examples.bulk(2)["templates"][0]["copies"])
    assert copies.shape == (8, 3, 3)
    grid = 3.104 * (np.indices((2, 2, 2)).reshape(3, -1).T + 0.5)
    np.testing.assert_allclose(copies[:, 0], grid, atol=0, rtol=0)
    lengths = np.linalg.norm(copies[:, 1:] - copies[:, :1], axis=2)
    np.testing.assert_allclose(lengths, 0.9572, atol=2e-15, rtol=0)
    for origin in ([[1, 2]], [[np.nan, 0, 0]]):
        with pytest.raises(ValueError):
            examples.group("water", examples.WATER, examples.XW, origin)


def test_box4(modules):
    fixtures = modules("native_tables.examples")
    parser = modules("native_tables.schema")
    req = fixtures.mixture()
    for test in (req, fixtures.shifted(req)):
        z, items = parser.decode(test)
        assert z == [1, 6, 7, 8] and len(items) == 4
        assert sum(len(t[1]) for t in items.values()) == 8
        assert sum(t[1].size for t in items.values()) == 99
        for s, x in items.values():
            assert np.all((x.mean(1) >= 0) & (x.mean(1) < 32.0))


@pytest.mark.parametrize(
    "case",
    [
        "neutrality",
        "linear",
        "duplicate",
        "wrapped",
        "flag",
        "box",
        "fields",
        "interval",
        "isotope",
        "implicit",
        "mapping",
        "nonfinite",
        "fake",
        "boolean",
        "diameter",
    ],
)
def test_rejections(modules, case):
    req = modules("native_tables.examples").mixture()
    group = req["templates"][0]
    x = group["copies"]
    if case == "neutrality":
        req["templates"].pop()
    elif case == "linear":
        x[0] = [[2.0, 3.0, 4.0], [1.0, 3.0, 4.0], [3.0, 3.0, 4.0]]
    elif case == "duplicate":
        req["templates"][1]["name"] = group["name"]
    elif case == "wrapped":
        x[1] = (np.asarray(x[0]) + [32.0, 0.0, 0.0]).tolist()
    elif case == "flag":
        req["mode"] = "mutual"
    elif case == "box":
        req["box_A"] = 24.0
    elif case == "fields":
        req["weights"] = "x"
    elif case == "interval":
        req["save_every"] = 3
    elif case == "isotope":
        group["smiles"] = "[O:1]([2H:2])[H:3]"
    elif case == "implicit":
        group["smiles"] = "[OH:1][H:2]"
    elif case == "mapping":
        group["smiles"] = "[O:1]([H:2])[H:2]"
    elif case == "nonfinite":
        x[0][2][1] = np.nan
    elif case == "fake":
        x[0][0][2] += 4.0
    elif case == "boolean":
        x[0][0][2] = True
    else:
        group["smiles"] = "[H:1][O:2][N:3]=[N:4][O:5][H:6]"
        group["copies"] = [[[0, 0, 1], [0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [3, 0, 1]]]
    with pytest.raises(ValueError):
        modules("native_tables.schema").decode(req)


def test_json_and_writes(modules, tmp_path):
    e = modules("native_tables.export")
    path = tmp_path / "req.json"
    path.write_text('{"mode":"static","mode":"mutual"}')
    with pytest.raises(ValueError, match="Repeated"):
        e.request(path)
    req = modules("native_tables.examples").mixture()
    with pytest.raises(FileExistsError):
        e.execute(tmp_path, req, path)
    bad = tmp_path / "bad"
    with pytest.raises(FileNotFoundError):
        e.execute(tmp_path, req, bad)
    assert not bad.exists()


def test_manifest_only_slice_and_tamper(modules, tmp_path):
    q = modules("native_tables.inference")
    s = modules("nonbonded.identity")
    x = tmp_path / "a"
    x.write_bytes(b"abc")
    plan = {"files": {"a": s.digest(x)}}
    q.copy_selection(tmp_path, tmp_path / "copy", plan)
    assert (tmp_path / "copy" / "a").read_bytes() == b"abc"
    x.write_bytes(b"abd")
    with pytest.raises(ValueError, match="Invalid selected"):
        list(q.checked_files(tmp_path, plan))


def test_periodic_types_are_graph_equivalence_classes(modules):
    pytest.importorskip("molpy")
    p = modules("native_tables.periodic")
    t = dict(
        smiles="water",
        z=[8, 1, 1],
        q=[-0.8, 0.4, 0.4],
        core=[6.0, 1.0, 1.0],
        grid=[4.0, 5.0, 5.0],
        category=[5, 1, 1],
        blocks=[1, 5],
        abcd=np.arange(1.0, 25.0).reshape(3, 2, 4),
    )
    ties = {"water": [1, 0, 0]}
    with pytest.raises(ValueError, match="inequivalent"):
        p.site_types({"w": t}, ties)
    t["abcd"][2] = t["abcd"][1]
    rows, ids = p.site_types({"w": t, "another": t}, ties)
    assert len(rows) == 2 and ids["another"] == ids["w"] == [1, 2, 2]
    np.testing.assert_array_equal(p.pair(rows[0], rows[1])[3:], t["abcd"][0, 0])
    np.testing.assert_array_equal(p.pair(rows[1], rows[0])[3:], t["abcd"][1, 1])


def test_compiled_periodic_physics(modules):
    torch = pytest.importorskip("torch")
    q = modules("native_tables.oracle")
    p = modules("nonbonded.pair_export")
    a = np.array([-0.4, 5.0, 4.2, 88.0, 4.0, 21.0, 1.1])
    b = np.array([0.2, 1.0, 4.2, 13.0, 4.5, 9.0, 0.8])
    x = np.zeros((4, 2, 3))
    x[:, 1, 0] = [1.85, 10.0, 13.0, 30.15]
    tt = torch.from_numpy(x).requires_grad_(True)
    args = (
        tt,
        32.0,
        torch.tensor([0]),
        torch.tensor([1]),
        torch.from_numpy(a[None]),
        torch.from_numpy(b[None]),
    )
    report = torch._dynamo.explain(q.short)(*args)
    assert report.graph_count == 1 and not report.graph_break_count
    v = torch.compile(q.short, fullgraph=True, backend="eager")(*args)
    force = -torch.autograd.grad(v.sum(), tt)[0]
    e, f = p.pair_value(np.array([1.85, 10.0, 13.0, 1.85]), a, b, p.REAL)
    np.testing.assert_allclose(v.detach().numpy(), e, atol=1e-10, rtol=0)
    np.testing.assert_allclose(force[:, 1, 0], f * [1.0, 1.0, 1.0, -1.0], atol=1e-9, rtol=0)
    np.testing.assert_array_equal(force.sum(1), 0.0)


def test_extra_length_requires_molecule_id_split(modules):
    req = modules("native_tables.examples").ethanol()
    decode = modules("native_tables.schema").decode
    z, items = decode(req)
    assert z == [1, 6, 8] and items["ethanol"][1].shape == (2, 9, 3)
    with pytest.raises(ValueError, match="diameter"):
        decode(dict(req, method="overlay"))
    with pytest.raises(ValueError, match="Unknown"):
        decode(dict(req, compact=True))
    with pytest.raises(ValueError, match="Unknown"):
        decode(dict(req, method=0))


def test_exclude_central_image_only(modules):
    q = modules("native_tables.molecular")
    p = modules("nonbonded.pair_export")
    a = np.array([-0.4, 5.0, 4.2, 88.0, 4.0, 21.0, 1.1])
    b = np.array([0.2, 1.0, 4.2, 13.0, 4.5, 9.0, 0.8])
    r = np.array([0.7, 1.0, 1.8, 3.0, 9.4, 11.7, 12.0])
    e, f = q.terms(r, a, b, True)
    v, g = q.terms(r, a, b, False)
    s, h = p.pair_value(r, a, b, p.REAL)
    np.testing.assert_allclose(v - e - s, p.REAL * a[0] * b[0] / r, rtol=0, atol=1e-10)
    np.testing.assert_allclose(g - f - h, p.REAL * a[0] * b[0] / r**2, rtol=0, atol=1e-10)
    step = 1e-5
    for internal in (True, False):
        y = r[:-1]

        def energy(offset):
            return q.terms(y + offset * step, a, b, internal)[0]

        fd = (energy(2) - 8 * energy(1) + 8 * energy(-1) - energy(-2)) / (12 * step)
        np.testing.assert_allclose(fd, q.terms(y, a, b, internal)[1], rtol=1e-8, atol=1e-7)


def test_force_consistency_at_tail_inflection(modules):
    import io

    q = modules("native_tables.molecular")
    a = np.array([0.418, 1.0, 5.0, 12.0, 4.8, 4.1, 0.86])
    stream = io.StringIO()
    n = q.knots(stream, "W", a, a, False)
    data = np.loadtxt(stream.getvalue().splitlines()[4:])
    assert data.shape == (n, 4)
    np.testing.assert_array_equal(data[[0, -1], 1], [0.45, 12.0])
    v, g = q.terms(data[:, 1], a, a, False)
    np.testing.assert_allclose(data[:, 2], v, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(data[:, 3], g, rtol=0.0, atol=1e-12)
