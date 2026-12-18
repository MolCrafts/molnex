"""Cache keys, shared coefficients, electrostatic switches and source numbering."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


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


def fragment():
    return dict(
        smiles="[O:1]([H:2])[H:3]", xyz=[[0.0, 0.0, 0.0], [0.757, 0.0, 0.586], [-0.757, 0.0, 0.586]]
    )


def test_permutation_shared_graph_ids(module):
    f = module("compiled_cluster.fixtures")
    water = fragment()
    other = f.remap(water)
    other["xyz"] = (np.asarray(other["xyz"]) + [3.0, 0.0, 0.0]).tolist()
    pair = f.request([water, other], "P")
    plan = f.mapping.decode(pair)
    assert len(plan.templates) == 1 and plan.pairs == ((0, 0),)
    assert plan.plan()["active"]["coefficients"] == 624
    e = np.concatenate([v[1][0] for v in plan.items.values()])
    np.testing.assert_array_equal(plan.restore(e), np.concatenate((water["xyz"], other["xyz"])))
    assert f.mapping.decode(dict(pair, branch="J")).plan()["active"]["coefficients"] == 312
    for change in (
        dict(steps=True),
        dict(steps=1),
        dict(branch="P2"),
        dict(profile="gas22"),
        dict(permanent_rank=0),
    ):
        with pytest.raises(ValueError):
            f.mapping.decode(dict(pair, **change))


def test_stereochemical_identity(module):
    m = module("compiled_cluster.mapping")
    s = "[C@:1]([H:2])([F:3])([Cl:4])[Br:5]"
    a = m.mapped_template(s)[0]
    b = m.mapped_template(s.replace("@", "@@"))[0]
    assert a != b and m.mapped_template(a)[0] == a
    with pytest.raises(ValueError):
        m.mapped_template("[O:1]([H:2])[H:2]")
    with pytest.raises(ValueError):
        m.mapped_template("[H:1][O-:2]")


def test_duplicate_template_and_transposed_blocks(module):
    f = module("compiled_cluster.fixtures")
    a = module("compiled_cluster.assemble")
    w = fragment()
    co2 = dict(
        smiles="[O:1]=[C:2]=[O:3]", xyz=[[0.0, 0.0, 3.0], [1.16, 0.0, 3.0], [2.32, 0.0, 3.0]]
    )
    other = dict(w, xyz=(np.array(w["xyz"]) + [3.2, 0, 0]).tolist())
    plan = f.mapping.decode(f.request([w, co2, other], "S"))
    assert len(plan.pairs) == 2 and len(plan.templates) == 2
    blocks = list(plan.blocks())
    assert blocks[0][2] == blocks[-1][2] and blocks[0][3] != blocks[-1][3]
    values = np.arange(72).reshape(3, 3, 4, 2)
    pairs = {blocks[0][2]: values}
    x, y = [a.block(pairs, *v[2:]) for v in (blocks[0], blocks[-1])]
    np.testing.assert_array_equal(x, y.swapaxes(0, 1))
