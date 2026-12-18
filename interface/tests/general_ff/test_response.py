"""Regression checks for the field response, selection and fail-closed gate."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import packed


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(packed.__file__).parent / "response"))
    return tuple(
        importlib.import_module(name)
        for name in (
            "response_core",
            "response_checks",
            "response_verify",
            "response_gate",
            "tensor_source",
        )
    )


def fixture_data():
    g = torch.Generator().manual_seed(39)
    size = 7
    eye = torch.eye(3, dtype=torch.double)
    xyz = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.05, 0.0], [-0.35, 1.0, 0.06]], dtype=torch.double)
    return dict(
        uid=[str(i) for i in range(size)],
        part=["train"] * 6 + ["test"],
        mask=torch.ones((size, 3), dtype=torch.bool),
        element=torch.tensor([[3, 0, 0]] * size),
        xyz=xyz.expand(size, 3, 3).clone()
        + 0.04 * torch.randn(size, 3, 3, generator=g, dtype=torch.double),
        target=1.5 * eye.expand(size, 3, 3),
        node=torch.randn(size, 3, 24, generator=g, dtype=torch.double),
        context=torch.randn(size, 3, 256, generator=g, dtype=torch.double),
        avg=torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, 0.5, 0.5]], dtype=torch.double
        ).expand(size, 3, 3),
    )


@pytest.mark.parametrize("arm", ["element", "atom", "context"])
def test_packed_derivatives_and_solves(api, arm):
    core, checks, audit, _, _ = api
    d = core.Data(fixture_data(), "cpu", {"train"})
    assert "6" not in d.uid
    (block,) = d.to_device(core.plan(d.sizes, [5, 1, 2], 16))
    b = d.batch(block, arm)
    report = checks.parity(core.initialize(arm, "cpu"), b, 3)
    assert max(report["errors"].values()) < 1e-10
    net = core.initialize(arm, "cpu")
    with torch.no_grad():
        _, terms, a, p, info = core.compute(net, b)
    assert not terms[3:].count_nonzero() and not info.any()
    torch.testing.assert_close(a[:, 1], a[:, 2])
    x, res, low = audit.solve(b["xyz"][2].numpy(), a[2].numpy())
    assert res < 1e-10 and low > 0
    np.testing.assert_allclose(x, p[2].numpy(), rtol=0, atol=1e-11)
    b["xyz"] *= 1.2
    _, _, same, different, _ = core.compute(net, b)
    torch.testing.assert_close(same, a, rtol=0, atol=0)
    assert not torch.allclose(different, p)


def test_isolated_site_and_two_site_gradcheck(api):
    core, _, audit, _, _ = api
    a = torch.tensor([[0.4], [0.87]], dtype=torch.double)
    p, info = core.response(torch.zeros((2, 1, 3), dtype=torch.double), a)
    torch.testing.assert_close(p, torch.eye(3, dtype=torch.double) * a[:, :, None])
    assert not info.any()
    x = torch.tensor([[[0.0, 0.0, 0.0], [1.1, 0.45, 0.15]]], dtype=torch.double, requires_grad=True)
    v = a.T.contiguous().requires_grad_()
    assert torch.autograd.gradcheck(lambda x, v: core.response(x, v)[0], (x, v))
    with pytest.raises(ValueError, match="Invalid static"):
        audit.solve(x.detach().numpy()[0], np.array([0.4, -0.1]))
    with pytest.raises(ValueError, match="Overlapping"):
        audit.solve(np.zeros((2, 3)), np.array([0.4, 0.1]))


def test_capacity_and_masks(api):
    core, *_ = api
    sizes = np.array([5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 11, 11, 11])
    blocks = core.plan(sizes, np.arange(len(sizes)), 16, 137)
    assert len(blocks) == 8
    actual = []
    for n, ids, count in blocks:
        assert count <= len(ids) == 16 // n and np.all(ids[count:] == -1)
        assert np.all(sizes[ids[:count]] == n)
        actual.extend(ids[:count])
    assert sorted(actual) == list(range(len(sizes)))
    with pytest.raises(ValueError, match="capacity"):
        core.plan(sizes, [10], 8)
    with pytest.raises(ValueError, match="power"):
        core.plan(sizes, [0], 20)


def test_tensor_convention_and_bootstrap(api):
    _, _, audit, _, source = api
    a = source.matrix([1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(a, [[1, 4, 5], [4, 2, 6], [5, 6, 3]])
    np.testing.assert_allclose(audit.anisotropy(np.diag([3.0, 2.0, 2.0])), 1.0)
    np.testing.assert_allclose(audit.scores(a, a, 4), 0.0)
    rows = [dict(uid="a", group="same"), dict(uid="b", group="same"), dict(uid="c", group="other")]
    scores = {
        row["uid"]: {"element": np.ones(5), "atom": np.ones(5) * 0.4, "context": np.ones(5) * 0.4}
        for row in rows
    }
    result = audit.summarize(rows, scores, True)
    assert result["scaffolds"] == 2 and result["largest_group"] == 2
    assert audit.choose(result) == "atom"
    for v in scores.values():
        v["context"] *= 0.5
    assert audit.choose(audit.summarize(rows, scores, True)) == "context"
    for v in scores.values():
        v["context"][1] = 1.5
        v["atom"][0] = 1.1
    assert audit.choose(audit.summarize(rows, scores, True)) == "element"


def test_stale_response_proof(api, tmp_path):
    core, _, _, gate, _ = api
    with pytest.raises(FileNotFoundError):
        gate.require_go({"arm": "context"}, tmp_path)
    (tmp_path / "signoff.json").write_text(json.dumps(dict(decision="GO", key="wrong")))
    (tmp_path / "review.json").write_text("{}")
    with pytest.raises(ValueError, match="stale"):
        gate.require_go({"arm": "context"}, tmp_path)
    with pytest.raises(ValueError, match="GPU"):
        gate.configure(core.Data(fixture_data(), "cpu", {"train"}), {}, "atom")
    with pytest.raises(ValueError):
        core.initialize("unknown", "cpu")
