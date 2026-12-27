"""Test nonadditive identities and the finite, single-point 22 Å window."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def three(monkeypatch):

    pytest.importorskip("molpy")
    here = Path(__file__).resolve()
    src = here.parents[3] / "benchmarks/general_ff"
    for k in (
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
        monkeypatch.syspath_prepend(str(src / k))
    monkeypatch.syspath_prepend(str(here.parent))
    return importlib.import_module("rank_three.measure")


def test_longer_cluster_is_opt_in(three):
    design = three.design
    cfg = design.settings("P2")
    water = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.927, 0.0]])
    molecules = [
        dict(smiles="[O:1]([H:2])[H:3]", xyz=(water + [i, 0.0, 0.0]).tolist()) for i in (0, 10, 20)
    ]
    req = dict(cfg, steps=0, profile="gas22", molecules=molecules)
    settings, items, z = design.export.decode(req)
    assert settings == cfg and len(items) == 3 and z == [1, 8]
    assert design.finite.distance_limit(req) == 22.0
    assert design.finite.gas_window(req) == (22.0, 24.0)
    for delta in (dict(steps=1), dict(profile="gas16"), dict(profile="gas20"), dict(profile=False)):
        with pytest.raises(ValueError):
            design.export.decode(req | delta)
    with pytest.raises(ValueError):
        design.finite.check_distances(np.array([[0.0, 0.0, 0.0], [22.0, 0.0, 0.0]]), 22.0)


def test_no_three_body_from_pair_terms(three):
    source = {}
    for key, p, ind, disp in (
        ("abc", 6.0, -3.5, 9.0),
        ("ab", 1.0, -1.0, 3.0),
        ("bc", 2.0, -1.0, 3.0),
        ("ca", 3.0, -1.0, 3.0),
    ):
        source[key] = dict(terms=[p, ind, disp], interaction=p + ind + disp, monomers=list(key))
    check = three.audit.parity(source, "P60")
    assert check["nonadditive"] == check["induction"] == -0.5
    assert check["permanent"] == check["overlay"] == 0
    for name in ("P2", "S60"):
        with pytest.raises(ValueError):
            three.audit.parity(source, name)
    source["ca"]["monomers"].reverse()
    with pytest.raises(ValueError):
        three.audit.parity(source, "P60")
    source["ca"]["monomers"].reverse()
    source["ca"]["terms"][0] += 0.01
    source["ca"]["interaction"] += 0.01
    with pytest.raises(ValueError):
        three.audit.parity(source, "P60")


def test_resample_entire_crystals(three):
    ids = np.repeat(np.arange(23), 3)
    truth = np.zeros(69)
    values = {"near": np.tile([1.0, 2.0, 3.0], 23), "far": np.tile([2.0, 2.0, 5.0], 23)}
    out = three.summarize(truth, values, ids, [("near", "far")])
    delta = out["contrasts"]["near-far"]
    assert out["crystals"] == 23
    np.testing.assert_allclose(
        [delta[k][0] for k in ("mean", "lower", "upper")], -1.0, rtol=0, atol=1e-11
    )
    with pytest.raises(ValueError):
        three.summarize(truth, values, np.zeros_like(ids), [("near", "far")])
