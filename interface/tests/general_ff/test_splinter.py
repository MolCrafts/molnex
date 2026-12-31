"""Small self-contained interaction tests with constructed graphs and charges."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

import packed


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(packed.__file__).parent / "interactions"))
    return tuple(
        importlib.import_module("splinter_" + k) for k in ("prepare", "score", "stats")
    )


def test_sapt_records_and_order(tools):
    prep, _, _ = tools
    a = [-1, -3, 3, 0, -1]
    b = [-0.5, -2, 2, 0, -0.5]
    meta = ",".join(map(str, ["pair", 0, 1, -1, *a, *a, *b, *b, 1]))
    lines = f"2\n{meta}\nNa 0 0 0\nCl 0 0 5\n".encode()
    info, elements, x, aug, jun, error = prep.fields("pair.xyz", lines)
    assert info == (1, -1, 1)
    assert elements == [b"Na", b"Cl"]
    assert x == [0, 0, 0, 0, 0, 5]
    assert (aug, jun, error) == (-2, -3, 0)
    for bad in (
        lines + lines,
        lines.replace(b"Cl 0", b"Cl extra 0"),
        lines.replace(b"Cl 0", b"Cl nan"),
    ):
        with pytest.raises(ValueError):
            prep.fields("pair.xyz", bad)
    with pytest.raises(ValueError, match="metadata"):
        prep.fields("wrong.xyz", lines)
    with pytest.raises(ValueError, match="scaled"):
        prep.fields("pair.xyz", lines.replace(b"-3,", b"-4,", 1))
    with pytest.raises(ValueError, match="SAPT"):
        prep.fields("pair.xyz", lines.replace(b"-0.5,", b"-0.6,", 1))


def test_template_stretch_and_attachment(tools):
    prep, _, _ = tools
    template = dict(
        x=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0, 0]],
        single=False,
        pairs=[[0, 1], [0, 2]],
        z=[6, 1, 8],
    )
    data = np.array([template["x"]] * 3)
    data[1, 1, 0] = 1.55
    data[2] += 3.0
    ratio, moved = prep.stretch(data, template)
    np.testing.assert_allclose(ratio, [0, 0.55, 0])
    np.testing.assert_array_equal(moved, [False, True, False])


def test_static_interaction_units_and_symmetry(tools):
    _, score, _ = tools
    a = np.array([[1.0], [-1.0]])
    b = np.array([[-1.0, 0.0], [0.0, 1.0]])
    x = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 4.0], [3.0, 0.0, 4.0]]])
    dist, energy = score.compute(x, a, b)
    np.testing.assert_allclose(energy, [-score.COULOMB / np.array([4, 5])])
    assert dist[0] == 4
    _, other = score.compute(x[:, [1, 2, 0]], b, a)
    np.testing.assert_allclose(energy, other)
    y = x[:, :, [2, 1, 0]] + np.array([3, 4, 1])
    d, values = score.scalar(y[0].tolist(), a.tolist(), b.tolist())
    assert d == dist[0]
    np.testing.assert_allclose(values, energy[0])
    with pytest.raises(ValueError, match="distance"):
        score.compute(x * 0, a, b)


def test_pair_weights_and_boundaries(tools):
    _, score, stats = tools
    a = dict(name="a", single=False, net=0, overlap="trained")
    b = dict(a, name="b", net=-1, overlap="reserved")
    pairs = [
        score.pair_info(a, a),
        score.pair_info(a, b),
        score.pair_info(dict(b, single=True), b),
    ]
    rows = np.zeros(6, dtype=score.DTYPE)
    rows["min_r"] = [1.99, 2, 2.77, 3, 4, 1]
    rows["pair"] = [0, 0, 0, 0, 1, 2]
    rows["energy"][:] = np.array([1, 1, 1, 1, -11, 900])[:, None]
    masks = dict(stats.masks(rows, pairs))
    assert [int(masks[k].sum()) for k in ("main", "fixed_ion", "seen_1", "seen_2")] == [
        5,
        1,
        1,
        4,
    ]
    assert [int(masks[k].sum()) for k in ("lt2", "2to3", "3to4", "ge4")] == [1, 2, 1, 1]
    main = stats.describe(rows, pairs, masks["main"])
    for name in score.MODELS:
        assert main["stats"][name]["pair_mae"] == 6
        assert main["stats"][name]["mae"] == 3
        assert main["stats"][name]["bias"] == -7 / 5


def test_native_gaff_nonbonded_assignments(tools):
    from compare import amber_tables as amber

    row = dict(
        smiles="[H:2][O:1][H:3]",
        net=0,
        z=[8, 1, 1],
        symbols=["O", "H", "H"],
        pairs=[[0, 1], [0, 2]],
        x=[[0, 0, 0], [0.96, 0, 0], [-0.23, 0.94, 0]],
    )
    out = amber.assign(row)
    assert out["types"] == ["oh", "ho", "ho"]
    assert out["epsilon"] == pytest.approx([0.093, 0.0047, 0.0047])
    for changed in (dict(z=[1, 8, 1]), dict(pairs=[[0, 1]]), dict(net=1), dict(x=[[1, 2, 3]])):
        with pytest.raises(ValueError):
            amber.assign({**row, **changed})
    halide = dict(smiles="[Cl-:1]", net=-1, z=[17], bonds=[], x=[[0, 0, 0]])
    ion = amber.assign(halide)
    assert ion["types"] == ["Cl-"]
    assert ion["sigma"][0] == pytest.approx(2.513 * 2 ** (5 / 6))
    assert ion["epsilon"] == [0.035591]
