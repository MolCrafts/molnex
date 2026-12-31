"""Offline tests for the single graph-to-parameters contract."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from molzoo.general_ff import readout, render, vdw, weights
from molzoo.general_ff.base import SCHEMA, BaseModel, torsion_coefficients
from molzoo.general_ff.validation import ELEMENTS, digest
from molzoo.molff import load_base


@pytest.fixture
def single_checkpoint(tmp_path, archive):
    encoder = {**archive["core.npz"], **archive["context.npz"]}
    node = weights.NODE
    columns = [archive.get(f"z{z}.npz", archive["z1.npz"])[node] for z in ELEMENTS]
    encoder[node] = np.concatenate((*columns, encoder[node]), axis=1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(77)
        state = readout.Readout(64).state_dict()
    path = tmp_path / "base.pt"
    torch.save(
        {
            "schema": SCHEMA,
            "elements": list(ELEMENTS),
            "encoder": {k: torch.from_numpy(v) for k, v in encoder.items()},
            "readout": state,
            "lj": torch.from_numpy(vdw.INITIAL.copy()),
            "support": dict.fromkeys(vdw.NAMES, 1),
        },
        path,
    )
    return path


def test_one_readout_all_graphs(single_checkpoint):
    before = torch.get_rng_state()
    model = BaseModel(single_checkpoint, sha256=digest(single_checkpoint))
    assert torch.equal(before, torch.get_rng_state())
    assert model.n_parameters == 1_276_811
    with patch.object(model._net, "forward", wraps=model._net.forward) as count:
        table = model.compile({"small": "O", "chain": "CCO", "ring": "c1ccccc1"})
        assert count.call_count == 3
    assert render.PreparedTable(table).profile == "internal"
    assert table["source"] == digest(single_checkpoint)
    again = model.compile({"again": "CCO"})
    assert again["templates"]["again"] == table["templates"]["chain"]
    with pytest.raises(ValueError, match="neutral explicit-H domain"):
        model.predict("[NH4+]")


def test_reject_wrong_digest_before_loading(single_checkpoint, monkeypatch):
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("Unverified load"))
    with pytest.raises(ValueError, match="integrity"):
        load_base(single_checkpoint)


def test_reject_additional_state(single_checkpoint):
    checkpoint = torch.load(single_checkpoint, weights_only=True)
    checkpoint["backup_readout"] = checkpoint["readout"]
    torch.save(checkpoint, single_checkpoint)
    with pytest.raises(ValueError, match="Unexpected base model"):
        BaseModel(single_checkpoint, sha256=digest(single_checkpoint))


def test_universal_torsion_law():
    p = torch.tensor([0.0, 2.5, -6.5, -26.0], dtype=torch.float64)
    a = torch.full_like(p, 5.5)
    t = torch.zeros_like(p, requires_grad=True)
    c = torsion_coefficients(p, a, t)
    assert torch.equal(c, p)
    assert torch.equal(torch.autograd.grad(c.sum(), t)[0], a)
    x = torch.linspace(-1, 1, 65, dtype=p.dtype)[:, None]
    grid = torsion_coefficients(p, a, x)
    assert (grid.diff(dim=0) > 0).all()
    assert torch.isfinite(grid).all()
