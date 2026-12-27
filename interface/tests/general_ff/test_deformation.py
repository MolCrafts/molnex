"""Invariants of the optional table, including response terms outside normal geometries."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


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


def graph_case(module):
    r = module("deformation.records")
    s = module("deformation.shape")
    rng = np.random.default_rng(125)
    n = 8
    bonds = np.array([[0, 1], [0, 2], [3, 0], [3, 4], [5, 4], [5, 6], [5, 7]])
    z = np.array([6, 1, 1, 6, 6, 7, 1, 1])
    eq = np.array([0, 1, 1, 3, 4, 5, 6, 6])
    values = rng.normal(size=(n, 518))
    values[:, 0] *= 0.05
    values = values[eq]
    nodes = rng.normal(size=(n, 24))
    nodes[:, :12] = np.eye(12)[[1, 0, 0, 1, 1, 2, 0, 0]]
    g = r.Graph(
        z, rng.normal(size=(len(bonds), 6)), bonds, nodes, eq, np.zeros((n, 4), int), values
    )
    w = dict(center=rng.normal(size=512), pcs=rng.normal(size=(512, 32)) / 100.0)
    t = s.features(g, w)
    w.update(length=np.zeros(t.length.shape[1]), cosine=np.zeros(t.cosine.shape[1]))
    w["length"][0] = 0.65
    w["cosine"][0] = -0.25
    coefs = rng.normal(size=t.node.shape[1] * 7) * 0.03
    xyz = rng.normal(size=(4, n, 3))
    return g, w, coefs, xyz


def test_equivalent_feature_averages_preserve_sparse_pair_keys(module):
    shape = module("deformation.shape")
    x = np.array([[1, 6], [2, 4], [3, 2], [4, 0]])
    ids = np.array([2**40, 3, 2**40, 3])
    np.testing.assert_array_equal(
        shape.equivalent(x, ids), [[2, 4], [3, 2], [2, 4], [3, 2]]
    )
    ends = np.column_stack((ids, [2**41, 6, 2**41, 7]))
    np.testing.assert_array_equal(
        shape.equivalent(x, ends), [[2, 4], [2, 4], [2, 4], [4, 0]]
    )
    with pytest.raises(ValueError):
        shape.equivalent(x[:3], ids)
    with pytest.raises(ValueError):
        shape.equivalent(x, -ids)


@pytest.mark.parametrize("channel", range(7))
def test_deformation_columns_match_sites_and_energy_gradient(module, channel):
    basis = module("deformation.basis")
    response = module("deformation.response")
    validation = module("deformation_native.validation")
    g, w, b, x = graph_case(module)
    b.reshape(7, -1)[np.arange(7) != channel] = 0
    t = response.export(g, w, b)
    v = response.corrections(t, x)
    np.testing.assert_allclose(
        v.sum(1) * basis.DEBYE, basis.design(g, x, w) @ b, rtol=0, atol=1e-11
    )
    assert abs(v).max() > 1.0e-8
    for i, xyz in enumerate(x):
        lab = validation.delta(t, torch.tensor(xyz))
        np.testing.assert_allclose(v[i], lab, atol=1e-12, rtol=0)
    field = torch.tensor(x[2])
    positions = torch.tensor(x[0], requires_grad=True)
    force = torch.autograd.grad((field * validation.delta(t, positions)).sum(), positions)[0]
    step = 2.0e-6
    opposite = response.corrections(t, np.stack([x[0] + step * x[1], x[0] - step * x[1]]))
    finite = ((opposite[0] - opposite[1]) * x[2]).sum() / (2 * step)
    np.testing.assert_allclose(finite, np.sum(force.numpy() * x[1]), atol=1e-8, rtol=0)
    np.testing.assert_allclose(force.sum(0), 0, atol=1e-11)


def test_motion_switch_symmetry_and_atom_reordering(module):
    r = module("deformation.response")
    records = module("deformation.records")
    g, w, b, x = graph_case(module)
    table = r.export(g, w, b)
    y = r.corrections(table, x)
    for k in (1.0, -1.0):
        op = np.linalg.qr(x[1, :3])[0] * k
        np.testing.assert_allclose(
            r.corrections(table, x @ op + 6.0), y @ op, atol=1.0e-11, rtol=0
        )
    order = np.array([3, 1, 7, 6, 2, 0, 4, 5])
    reindex = np.argsort(order)
    other = records.Graph(
        g.z[order],
        g.edges[::-1],
        reindex[g.bonds[::-1, ::-1]],
        g.nodes[order],
        g.eq[order],
        g.axes[order],
        g.state[order],
    )
    z = r.corrections(r.export(other, w, b), x[:, order])
    np.testing.assert_allclose(z, y[:, order], atol=1.0e-11, rtol=0)
    np.testing.assert_array_equal(0, r.corrections(r.export(g, w, b * 0), x))
    with pytest.raises(ValueError, match="Coincident"):
        r.corrections(table, x * 0)
    with pytest.raises(ValueError, match="Coefficient"):
        r.export(g, w, b[:2])


def test_planar_limit_and_nonbonded_symmetry(module):
    r = module("deformation.response")
    g, w, b, x = graph_case(module)
    b.reshape(7, -1)[np.arange(7) != 3] = 0
    plane = r.export(g, w, b)
    x[:, :, 2] = 0
    np.testing.assert_allclose(r.corrections(plane, x), 0, atol=1e-14)
    x[0, 0, 2] = 1e-5
    up = r.corrections(plane, x[:1])[0]
    x[0, 0, 2] = -1.0e-5
    down = r.corrections(plane, x[:1])[0]
    assert abs(up[:, 2]).max() > 0
    np.testing.assert_allclose(up[:, 2], -down[:, 2], atol=1.0e-13)


def test_response_table_order_lengths_and_switches(module):
    r = module("deformation.response")
    codec = module("deformation_native.codec")
    g, w, b, x = graph_case(module)
    t = r.export(g, w, b)
    data = codec.serialize(t)
    row = dict(z=g.z.tolist(), q=g.q.tolist(), bonds=g.bonds.tolist())
    v = codec.parse(row, data, "all")
    out = codec.block(v, 3, 9)
    assert out.shape == (len(g.z), 39)
    np.testing.assert_array_equal(out[:, 1], 9 + np.arange(len(out)))
    np.testing.assert_array_equal(out[0, 12:15], [10, 11, 12])
    np.testing.assert_allclose(r.corrections(v, x), r.corrections(t, x))
    with pytest.raises(ValueError, match="Disabled"):
        codec.parse(row, data, "local")
    data["lengths"][0] = 0.0
    with pytest.raises(ValueError, match="Invalid"):
        codec.parse(row, data, "all")


def test_ridge_reference_excludes_dev_and_conflicts(module):
    shape = module("deformation.shape")
    records = module("deformation.records")
    project = module("deformation.project")
    g, w, b, x = graph_case(module)
    for split, good in (("dev", True), ("fit", False)):
        row = records.Example("one", 0, split, g, x, x[:, 0], good)
        with pytest.raises(ValueError, match="Training"):
            shape.fit([row])
        with pytest.raises(ValueError, match="training"):
            records.pca([row])
    a = np.random.default_rng(125).normal(size=(100, 6))
    selected = np.array([0, 2, 4])
    beta = project.solve(a.T @ a, selected, 0.2)
    y = np.linalg.lstsq(
        np.vstack((a[:, selected], np.eye(3) * np.sqrt(0.2))),
        np.r_[a[:, -1], np.zeros(3)],
        rcond=None,
    )[0]
    np.testing.assert_allclose(beta[selected], y, atol=1.0e-12)
    np.testing.assert_array_equal(beta[[1, 3]], 0)
    with pytest.raises(ValueError, match="Invalid"):
        project.solve(a.T @ a, [0, 0], 0.1)


@pytest.mark.parametrize("extension", [129, 153])
def test_deformation_sections_survive_native_scan(module, extension):
    import molpy as mp

    codec = module("deformation_native.codec")
    frames = module("native_tables.frames")
    runner = module("native_nitrogen_work")
    g, w, b, x = graph_case(module)
    response = module("deformation.response").export(g, w, b)
    row = dict(z=g.z.tolist(), q=g.q.tolist(), bonds=g.bonds.tolist())
    n = len(g.z)
    raw = frames.isolated(
        x[0], [1] * n, [1] * n, g.q, [12.0], 10, bonds=g.bonds, tinker=[1] * n
    )
    script = (
        'boundary f f f\nread_data system.data fix kind NULL "Tinker Types"\n'
        "pair_style amoeba include mpole/rspace bond dihedral\n"
        "neigh_modify exclude molecule/intra all\n"
        "thermo_style custom step c_parts[5]\nrun 0\n"
    )
    plain = {"system.in": script, "system.data": raw}
    if extension == 153:
        stars = module("axis_balance.umbrella_codec")
        files = stars.inject(plain, [row], [response], {})
    else:
        files = codec.inject(plain, [row], [response])
    result = runner.inputs(files, x)
    sections = stars.SECTIONS if extension == 153 else codec.SECTIONS
    with mp.io.lammps.LammpsDumpReader(result["poses.dump"].encode()) as poses:
        np.testing.assert_array_equal([pose.coords for pose in poses], x)
    system = mp.io.read_lammps_data(result["system.data"].encode(), atom_sections=sections)
    columns = [system["atoms"][name] for fields in codec.SECTIONS.values() for name in fields]
    np.testing.assert_array_equal(np.column_stack(columns), codec.block(response, 1, 1))
    if extension == 153:
        values = [
            system["atoms"][column]
            for name, fields in sections.items()
            if name.startswith("MNXstar")
            for column in fields
        ]
        assert len(values) == 104
        np.testing.assert_array_equal(
            np.column_stack(values), stars.payload([row], [response], {})
        )
        with pytest.raises(ValueError):
            runner.inputs(
                dict(
                    files, **{"system.data": files["system.data"].replace("MNXstar12", "bad")}
                ),
                x,
            )
    with pytest.raises(ValueError):
        runner.inputs(
            dict(files, **{"system.data": files["system.data"].replace("MNXbonds", "wrong")}), x
        )


def test_linear_heavy_core_uses_all_sites_for_a_proper_rotation(module):
    basis = module("deformation.basis")
    x = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 1.0]]
    )
    r = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    ops = basis.align(np.stack([x, x @ r + [0.5, -1.0, 4.0]]), np.arange(5) < 3)
    np.testing.assert_array_equal(ops[0], np.eye(3))
    np.testing.assert_allclose(ops[1], r.T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(ops), 1.0, rtol=0, atol=1e-12)
