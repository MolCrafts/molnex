"""Keep graph coefficients constant across geometries and reject mismatched NH2 references."""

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


def example():
    row = dict(
        z=[7, 6, 1, 1],
        bonds=[[0, 1], [0, 2], [0, 3]],
        recipe=[[4, 1, 2, 3]] + [[0, 0, 0, 0]] * 3,
        q=[0.0] * 4,
        coeff=[[0.1, -0.05, 0.03, -0.04, 0.0]] + [[0.0] * 5] * 3,
        sites=[["amine", 0, 1, 2, 3]],
        gamma=[-0.2],
    )
    x = np.asarray([[0.0, 0.0, 0.0], [1.45, 0, 0], [-0.51, 0.79, 0.34], [-0.47, -0.84, 0.31]])
    return row, x


def test_native_amplitude_is_static_and_in_physical_units(module):
    n = module("nitrogen_axis.encode")
    row, x = example()
    first = n.records(row, x, 2)
    assert first == n.records(row, -x, 2)
    x[:, 2] = 0
    assert first == n.records(row, x, 2)
    assert first[0].type_id == 2 and first[0].axes == [3, 4, 5]
    lines = str(first[0]).splitlines()
    assert lines[0].split()[:5] == ["multipole-mnx-nh2", "2", "3", "4", "5"]
    np.testing.assert_allclose(
        np.fromstring(lines[1], sep=" ") * n.convert.ANGSTROM, [0, -0.2, -0.05]
    )
    off = n.records(dict(row, sites=[], gamma=[]), x, 2)
    assert str(off[0]).startswith("multipole-mnx-pair ")
    np.testing.assert_allclose(
        np.fromstring(str(off[0]).splitlines()[1], sep=" ") * n.convert.ANGSTROM, [0, 0, -0.05]
    )
    assert off[1:] == first[1:]


@pytest.mark.parametrize(
    "bad",
    [
        dict(z=[7, 6, 1, 6]),
        dict(z=[8, 6, 1, 1]),
        dict(bonds=[[0, 1], [0, 2], [0, 3], [1, 3]]),
        dict(gamma=[float("nan")]),
        dict(gamma=[-0.51]),
        dict(gamma=[]),
        dict(sites=[["amine", 0, 3, 1, 2]]),
        dict(sites=[["amine", 0, 1, 2, 3]] * 2, gamma=[-0.2, 0.2]),
    ],
)
def test_no_misplaced_gamma(module, bad):
    n = module("nitrogen_axis.encode")
    row, _ = example()
    with pytest.raises(ValueError):
        n.mark(dict(row, **bad))


def test_cannot_replace_an_unknown_multipole_block(module):
    n = module("nitrogen_axis.encode")
    row, x = example()
    with pytest.raises(ValueError):
        n.convert_prm("multipole 1 2 3 4\n", [row], x)
    x[3] = x[2]
    with pytest.raises(ValueError):
        n.records(row, x, 1)


def test_extension_refuses_unknown_source(module, tmp_path):
    overlay = module("nitrogen_axis.overlay")
    for name in overlay.SOURCES:
        (tmp_path / name).write_text("unsupported release")
    with pytest.raises(ValueError, match="Different LAMMPS source"):
        overlay.overlay(tmp_path, tmp_path / "build")
    assert not (tmp_path / "build").exists()
