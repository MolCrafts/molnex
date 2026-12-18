"""Keep the matched short-range diagnostic isolated from fitting and from topology terms."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def imported(monkeypatch):
    base = Path(__file__).resolve().parents[3]
    root = base / "benchmarks/general_ff"
    if not root.exists():
        root = base / "src"
    for d in (
        root,
        root / "periodic",
        root / "interactions",
        root / "matched",
        Path(__file__).parent,
    ):
        monkeypatch.syspath_prepend(str(d))
    return importlib.import_module


def test_metadata_sign_and_cancellation(imported):
    q = imported("matched_report")
    s = q.describe(
        np.array([2.0, 2.0]),
        np.array([-3.0, -1.0]),
        np.array([[1.0, -2.0, 0.0, 0.0, 0.0], [3.0, -2.0, 0.0, 0.0, 0.0]]),
    )
    assert s["mae"] == 1.0 and s["bias"] == 0.0 and s["electrostatic"] == 1.0
    assert s["remaining"] == 2.0 and s["opposite"] == 1.0 and s["cancellation"] == 2.0
    groups = q.groups(
        np.array([-1.0, 0.0, 1.0, 2.0]), np.array([1.9, 2.0, 3.0, 4.0]), np.array([1, 2, 0, 0])
    )
    for k in ("lt2", "two_three", "three_four", "ge4", "attractive"):
        assert groups[k].sum() == 1
    assert groups["repulsive"].sum() == 3


def test_thermo_parser_stops_before_set_messages(imported):
    bulk = imported("bulk_md")
    text = """Step Atoms PotEng E_vdwl E_coul
0 2 -1.0 0.1 -1.1
Loop time of 0.0 on 1 procs for 0 steps with 2 atoms
1 settings made for x
Step Atoms PotEng E_vdwl E_coul
0 2 -2.0 0.0 -2.0
Loop time of 0.0 on 1 procs for 0 steps with 2 atoms
"""
    out = bulk.series(text, text.splitlines()[0].split())
    assert [x[0, 2] for x in out] == [-1.0, -2.0]


def test_vacuum_pair_excludes_same_fragment_and_retains_tail(imported):

    q = imported("matched_pairs")

    def atom(charge, radius):
        return dict(
            {k: charge for k in q.MODELS}, core_e=1.0, k_inv_A=4.0, epsilon=0.25, sigma=radius
        )

    sites = [atom(0.5, 1.0), atom(0.5, 1.0), atom(-1.0, 3.0)]
    # The first two coincident sites belong to the same monomer.
    x = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [d, 0.0, 0.0]] for d in [2.0, 10.0, 15.0]])
    price = q.price(sites, 2, x)
    np.testing.assert_allclose(price["point_elec"], -q.K / x[:, 2, 0], rtol=0, atol=1.0e-12)
    assert price["lj"][0] == pytest.approx(2.0 * (0.2**6 - 0.2**12))
    np.testing.assert_array_equal(price["lj"][1:], 0.0)
    np.testing.assert_array_equal(price["correction"][1:], 0.0)
    np.testing.assert_allclose(price["cloud"] - price["point"], price["correction"], atol=1.0e-12)
    np.testing.assert_allclose(price["cloud_force"].sum(axis=1), 0.0, atol=1.0e-12)
    with pytest.raises(ValueError, match="Outside separation"):
        q.price(sites, 2, x * 0.01)
