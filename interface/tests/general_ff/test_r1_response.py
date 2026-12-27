"""R1-context training and deployment must represent the same graph function."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def module(monkeypatch):
    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for p in (root, root / "response"):
        monkeypatch.syspath_prepend(str(p))
    return importlib.import_module("r1_response.readout"), importlib.import_module("response_core")


@pytest.fixture
def case(module):
    m, core = module
    rng = np.random.default_rng(1137)
    z = [1, 8, 1, 6, 6, 7, 16, 17]
    g = np.array([5, 7, 5, 0, 0, 9, 4, 8])
    w = {k: rng.standard_normal(s) * 0.12 for k, s in m.SHAPE.items()}
    return z, g, rng.standard_normal((len(z), 512)), w


def test_export_matches_average_before_sigmoid(module, case):
    m, core = module
    z, g, x, w = case
    with torch.random.fork_rng(devices=[]):
        net = core.Readout(core.R1_ARM)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in w.items()}, strict=True)
    assert m.N == sum(p.numel() for p in net.parameters()) == 32903
    assert core.R1_ARM not in core.ARMS
    assert core.HIDDEN["context"] == 256
    e = torch.tensor([core.SITES.index(n) for n in z])
    avg = (g[:, None] == g[None, :]).astype(float)
    avg /= avg.sum(1, keepdims=True)
    args = (e, torch.from_numpy(avg), torch.from_numpy(x))
    y = net(*args)
    deployed = m.predict(z, g, x, w)
    np.testing.assert_allclose(y.detach().numpy(), deployed, atol=1e-13, rtol=0)
    assert y[0] == y[2] and y[3] == y[4]
    assert all(
        torch.isfinite(t).all() for t in torch.autograd.grad(y.sum(), tuple(net.parameters()))
    )
    p = np.array([3, 5, 6, 0, 4, 2, 7, 1])
    shifted = m.predict(np.array(z)[p].tolist(), g[p] * 17 + 4, x[p], w)
    np.testing.assert_allclose(shifted, deployed[p], atol=1e-13, rtol=0)
    compiled = torch.compile(net, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(*args), y)


def test_validate_disabled_or_unsupported_sites(module, case, tmp_path):
    m, _ = module
    z, g, x, w = case
    bad = g.copy()
    bad[0] = g[1]
    with pytest.raises(ValueError, match="different elements"):
        m.predict(z, bad, x, w)
    for sites, matrix in ((z[:-1] + [9], x), (z, x.astype(np.float32)), (z, x[:, :256])):
        with pytest.raises(ValueError, match="supported"):
            m.predict(sites, g, matrix, w)
    path = tmp_path / "weights.npz"
    np.savez(path, **w)
    h = m.digest(path)
    loaded = m.load(path, h)
    np.testing.assert_array_equal(m.predict(z, g, x, w), m.predict(z, g, x, loaded))
    w["bias"][0] = np.nan
    np.savez(path, **w)
    with pytest.raises(ValueError, match="changed"):
        m.load(path, h)
    with pytest.raises(ValueError, match="Invalid response weights"):
        m.load(path, m.digest(path))
