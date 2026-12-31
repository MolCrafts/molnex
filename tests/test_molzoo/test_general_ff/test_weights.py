"""Verify pinned bytes before decoding and preserve an independent caller's RNG stream."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from molzoo.general_ff import readout, validation, weights


@pytest.fixture
def directory():
    with TemporaryDirectory() as folder:
        yield Path(folder)


def test_shard_authentication_before_decoding(monkeypatch, directory):
    key = "core.npz"
    file = directory / key
    np.savez(file, sample=np.arange(3, dtype=np.float64))
    index = directory / "index.json"
    index.write_bytes(
        validation.encode({"shards": {key: {"hash": validation.digest(file), "slots": 3}}})
    )
    monkeypatch.setattr(weights, "INDEX", validation.digest(index))
    arrays = weights.load_shards(directory, [key, key])
    np.testing.assert_array_equal(arrays[key]["sample"], np.arange(3))
    with pytest.raises(ValueError, match="Unknown weight shard"):
        weights.load_shards(directory, ["../unlisted.npz"])
    monkeypatch.setattr(np, "load", lambda *_args, **_kwargs: pytest.fail("Decoded changed bytes"))
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed .*core.npz"):
        weights.load_shards(directory, [key])
    file.unlink()
    with pytest.raises(FileNotFoundError):
        weights.load_shards(directory, [key])
    index.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed .*index.json"):
        weights.load_shards(directory, [key])


@pytest.mark.parametrize("elements", [[], [0], [True], [6.0], [6, 118]])
def test_invalid_elements_are_rejected_before_open(directory, elements):
    with pytest.raises(ValueError, match="element set"):
        weights.load_encoder(directory, elements)


def test_models_share_only_authenticated_primary_and_preserve_rng(monkeypatch, directory):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(144)
        for filename in ("primary.pt", "late.pt"):
            state = {"network": readout.Readout().state_dict(), "config": {"width": 64}}
            torch.save(state, directory / filename)
    for key in ("spice", "joint"):
        path = directory / (key + ".json")
        names = ("primary.pt",) if key == "spice" else ("primary.pt", "late.pt")
        data = dict(
            models={k: validation.digest(directory / k) for k in names},
            fractions={"primary.pt": 0.25},
            settings={},
        )
        path.write_bytes(validation.encode(data))
        monkeypatch.setitem(weights.PROFILES, key, (path.name, validation.digest(path)))
    before = torch.get_rng_state().clone()
    cache = {}
    spice = weights.load_readouts(directory, "spice", cache=cache)[0]
    joint = weights.load_readouts(directory, "joint", cache=cache)[0]
    assert spice.primary is joint.primary and joint.late is not None
    assert joint.primary_fraction == 0.25 and len(cache) == 2
    for net in (joint.primary, joint.late):
        assert not net.training and not any(p.requires_grad for p in net.parameters())
    torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
    (directory / "primary.pt").write_bytes(b"changed")
    monkeypatch.setattr(torch, "load", lambda *_args, **_kw: pytest.fail("Decoded changed bytes"))
    with pytest.raises(ValueError, match="Changed .*primary.pt"):
        weights.load_readouts(directory, "spice")
