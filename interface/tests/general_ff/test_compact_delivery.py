"""Independent weight partitions, rank switches and narrow graph-only reconstruction."""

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


def prior(api):
    fake = api.archive.skeleton("prior")
    gen = torch.Generator().manual_seed(133)
    values = {}
    for key, v in fake.state_dict().items():
        values[key] = (
            torch.randn(v.shape, dtype=v.dtype, generator=gen) * 0.05
            if v.is_floating_point()
            else torch.zeros(v.shape, dtype=v.dtype)
        )
    fake.load_state_dict(values, strict=True, assign=True)
    return fake.eval().requires_grad_(False)


@pytest.fixture
def pieces(module, monkeypatch, tmp_path):
    api = module("compact_delivery.parts")
    monkeypatch.setattr(api.encoder, "prior", lambda unused: prior(api))
    params = {}
    for k in ("shared", "physical"):
        params[k] = {}
        for mode in ("local", "all"):
            params[k].update(
                {name: np.full(shape, 0.25) for name, shape in api.subset.shapes(k, mode).items()}
            )
    monkeypatch.setattr(api.readout, "restore", lambda unused: params)
    dst = tmp_path / "weights"
    code = api.package(dst, None, None)
    return api, dst, code


def test_point_uses_only_own_shards(pieces, tmp_path):
    api, dst, code = pieces
    config = ([8, 1, 1], 0, "physical", "off")
    keep = api.plan(dst, code, *config)
    assert set(keep["files"]) == {"core.npz", "z1.npz", "z8.npz"}
    assert keep["combined"] == 936704 - 10 * 256
    for path in dst.glob("*.npz"):
        if path.name not in keep["files"]:
            path.unlink()
    model, w = api.load(dst, code, *config)
    assert (
        not w
        and len(list(model.buffers())) == 0
        and not hasattr(model, "sites")
        and not hasattr(model, "layers")
    )
    target = tmp_path / "selected.pt"
    token = api.subset.write(target, model, w, "off")
    copy, other, meta = api.subset.load(target, token)
    assert not other and meta["rank"] == 0 and meta["elements"] == [1, 8]
    assert set(copy.state_dict()) == set(model.state_dict())
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, copy.state_dict()[k], atol=0, rtol=0)
    with pytest.raises(ValueError, match="archive"):
        api.subset.load(target, "0" * 64)


def test_rank_slicing_agrees_with_direct_selection(pieces):
    api, dst, code = pieces
    for variant in ("physical", "shared"):
        for rank in (1, 2):
            config = ([1, 6, 7, 8], rank, variant, "local")
            model, w = api.load(dst, code, *config)
            ref, values = api.subset.select(None, None, *config)
            assert api.subset.state_count(model, w) == api.subset.state_count(ref, values)
            names = api.names(*config)
            assert ("quadrupole.npz" in names) == (rank == 2)
            assert ("context.npz" in names) == (variant == "shared")
            assert set(w) == set(values) and "all" not in w
            for k, v in w.items():
                np.testing.assert_array_equal(v, values[k])
            for name, a in ref.state_dict().items():
                torch.testing.assert_close(model.state_dict()[name], a, atol=0, rtol=0)


def test_refuse_unrequested_or_damaged_weights(pieces):
    api, dst, code = pieces
    for config in [
        ([1], 0, "shared", "all"),
        ([1], True, "physical", "off"),
        ([], 1, "shared", "all"),
        ([2], 1, "shared", "local"),
        ([6], 1, "both", "all"),
    ]:
        with pytest.raises(ValueError, match="switches"):
            api.names(*config)
    (dst / "z8.npz").write_bytes(b"bad")
    api.load(dst, code, [1], 0, "physical", "off")
    with pytest.raises(ValueError, match="shard"):
        api.load(dst, code, [8], 0, "physical", "off")
    with pytest.raises(ValueError, match="index"):
        api.load(dst, "00", [1], 0, "physical", "off")
