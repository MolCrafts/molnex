"""Rigid translation and multi-frame index guards for rank-two fitting."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):

    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for key in (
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
        monkeypatch.syspath_prepend(str(root / key))
    return importlib.import_module


def water(api):
    axes = api("axes")
    return dict(
        smiles="[O:1]([H:2])[H:3]",
        z=[8, 1, 1],
        alpha=[0.8, 0.22, 0.22],
        q=[-0.8, 0.4, 0.4],
        recipe=[[axes.BISECT, 1, 2, 0], [axes.ZX, 0, 2, 1], [axes.ZX, 0, 1, 2]],
        coeff=[
            [0.0, 0.08, 0.02, 0.01, 0.0],
            [0.01, -0.05, 0.011, -0.02, 0.01],
            [0.01, -0.05, 0.011, -0.02, 0.01],
        ],
    )


def coordinates():
    x = np.asarray([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.2, 0.9, 0.0]])
    return np.stack(
        [
            np.concatenate([x, x @ [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] + r])
            for r in ([3.0, 0.1, 0.2], [-0.5, 3.4, 0.5], [0.5, -0.7, -2.8])
        ]
    )


def test_scalar_and_batch_permanent_frames(api):
    torch = pytest.importorskip("torch")
    terms = api("rank_fit.terms")
    w = water(api)
    x = torch.as_tensor(coordinates()[:, :3])
    # Vary the rotation per frame so a stale atom-index offset is visible.
    x[1] = x[1].roll(1, 1) + 3.2
    x[2] = x[2].roll(2, 1) - 2
    m, t = terms.moments(w, x)
    for i, row in enumerate(x):
        ref, q = api("native_rank.frames").original(w, row)
        torch.testing.assert_close(m[i], ref, rtol=0, atol=1e-14)
        torch.testing.assert_close(t[i] * 3, q, rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        terms.moments(dict(w, recipe=[[1, 1, 2, 3]] * 3), x)


def test_translation_swap_and_derivative(api):
    terms = api("rank_fit.terms")
    w = water(api)
    x = coordinates()
    y, _ = terms.fixed(w, w, x, force=True)
    other, _ = terms.fixed(w, w, x[:, [3, 4, 5, 0, 1, 2]], force=True)
    for k in ("delta", "polar", "original"):
        np.testing.assert_allclose(other[k], y[k], atol=1e-11, rtol=0)
        np.testing.assert_allclose(other[k + "_force"], -y[k + "_force"], atol=1e-11, rtol=0)
    for frame in x:
        assert max(terms.check(w, w, frame[None]).values()) < 1.0e-7
    zero = dict(w, coeff=np.zeros((3, 5)).tolist())
    base, _ = terms.fixed(zero, zero, x, force=True)
    for suffix in ("", "_force"):
        np.testing.assert_allclose(base["delta" + suffix], 0.0, atol=1e-12)
        np.testing.assert_allclose(base["polar" + suffix], base["original" + suffix], atol=1.0e-12)


def test_fixed_frames_against_charge_solver(api):
    w = water(api)
    x = coordinates()
    y, status = api("rank_fit.terms").fixed(w, w, x, force=True)
    prior = api("nonbonded.induction")
    d, e = prior.masks(w, w)
    pol = np.asarray(w["alpha"] * 2)
    q = np.asarray(w["q"] * 2)

    def energy(z):
        return np.array([prior.mutual_reference(frame, q, pol, d, e)[0] for frame in z])

    np.testing.assert_allclose(energy(x), y["original"], atol=1e-12, rtol=0)
    for i in range(3):
        shift = np.zeros_like(x)
        shift[:, 3:, i] = 1e-5
        fd = (energy(x - shift) - energy(x + shift)) / 2e-5
        np.testing.assert_allclose(fd, y["original_force"][:, i], atol=1e-8, rtol=0)
    assert status["minimum_eigenvalue"] > 0 and status["residual"] < 1e-12


def test_extended_single_point_is_explicit(api):
    cfg = dict(api("native_rank.fixtures").requests())["water-r2-P-cp-27"]
    h = cfg["molecules"][0]

    def atoms(d):
        return [h, dict(h, xyz=(np.asarray(h["xyz"]) + [d, 0, 0]).tolist())]

    selection = api("native_rank.selection")
    request = dict(cfg, molecules=atoms(14.1), profile="gas16", steps=0)
    selection.decode(request)
    api("rank_cluster.export").decode(request)
    assert api("native_release.finite").gas_window(request) == (16.0, 19.0)
    for change in (
        dict(profile="gas14"),
        dict(profile="gas17"),
        dict(profile=[]),
        dict(molecules=atoms(16.01)),
        dict(steps=True),
        dict(steps=1),
    ):
        with pytest.raises(ValueError):
            selection.decode(dict(request, **change))
