"""Periodic multipole selection and independent Ewald limits."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def get(monkeypatch):

    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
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
    ):
        monkeypatch.syspath_prepend(str(src / k))
    monkeypatch.syspath_prepend(str(src))
    return lambda suffix: importlib.import_module("rank_box." + suffix)


def cell(get, **overrides):
    examples = importlib.import_module("native_release.examples")
    x = examples.casebook()["water3-mutual"]["molecules"]
    return dict(
        dict(
            permanent_rank=2,
            polarization=True,
            penetration=True,
            short_range="27A",
            steps=16,
            save_every=2,
            box_A=26.0,
            templates=[dict(name="water", smiles=x[0]["smiles"], copies=[m["xyz"] for m in x])],
        ),
        **overrides,
    )


def test_periodic_flags_and_native_terms(get):
    export = get("export")
    for rank in (0, 1, 2):
        for polar in (False, True):
            if not rank and not polar:
                continue
            req = cell(get, permanent_rank=rank, polarization=polar)
            cfg, items, elements = export.decode(req)
            assert cfg["polarization"] == polar and cfg["permanent_rank"] == rank
            assert elements == [1, 8] and len(items["water"][1]) == 3
            script, key = export.input_text(req, [], export.MESH)
            assert "fix bodies all rigid/nve molecule" in script
            assert ("mpole polar" in script) == polar
            assert ("polarization MUTUAL" in key) == polar
            assert ("pewald-alpha" in key) == polar
            assert "pme-grid 64" in key and "python" not in script
            single, _ = export.input_text(dict(req, steps=0), [], export.MESH)
            assert "run 0\nunfix evaluate" in single and "rigid/nve" not in single


@pytest.mark.parametrize(
    "invalid",
    [
        {"permanent_rank": False},
        {"permanent_rank": 0, "polarization": False},
        {"permanent_rank": 3},
        {"short_range": "off"},
        {"penetration": False},
        {"solver": "pppm"},
        {"polarization": 0},
        {"box_A": 24.0},
        {"box_A": 32.1},
        {"steps": 4097},
        {"save_every": 3},
    ],
)
def test_unsupported_request(get, invalid):
    with pytest.raises(ValueError):
        get("export").decode(cell(get, **invalid))


def test_congruent_poses(get):
    export = get("export")
    x = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 2.0, 0], [0.0, 0.0, 3.0]])
    rot = np.array([[0.0, 1.0, 0.0], [-1.0, 0, 0], [0, 0, 1.0]])
    export.congruent(np.stack([x, x @ rot + np.array([1.0, 9.0, 1.0])]))
    with pytest.raises(ValueError, match="rotation"):
        export.congruent(np.stack([x, -x]))
    req = cell(get)
    req["templates"][0]["copies"][1][0][0] += 0.007
    with pytest.raises(ValueError, match="rotation"):
        export.decode(req)


def test_unscreened_rank_two_contractions(get):
    ref = get("reference")
    fun = get("ewald")
    import torch

    x = torch.tensor(
        [[0.2, -0.1, 0.7], [1.5, 1.4, -0.6], [-0.8, 0.9, 2.6]],
        dtype=torch.double,
        requires_grad=True,
    )
    gen = torch.Generator().manual_seed(137)
    q = x.new_tensor([0.3, 0.2, -0.5])
    d = torch.randn(3, 3, dtype=x.dtype, generator=gen) * 0.1
    raw = torch.randn(3, 3, 3, dtype=x.dtype, generator=gen) * 0.05
    t = (raw + raw.transpose(1, 2)) / 2
    t -= torch.eye(3, dtype=x.dtype) * torch.diagonal(t, dim1=1, dim2=2).sum(1)[:, None, None] / 3
    i, j = torch.triu_indices(3, 3, 1)
    vacuum = ref.cluster.permanent(x[None], q, d[None], t[None], i, j).sum() * ref.ELECTRIC
    result, pol, info = fun.energy(
        x,
        q,
        d,
        t,
        30.0,
        None,
        torch.eye(3, dtype=x.dtype),
        0.0,
        x.new_zeros((1, 3)),
        x.new_zeros(1),
    )
    assert pol.item() == 0 and info is None
    torch.testing.assert_close(result, vacuum, atol=1.0e-12, rtol=0)
    diff = torch.autograd.grad(result - vacuum, x)[0]
    assert diff.abs().max() < 1.0e-12
