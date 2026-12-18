"""Small deterministic model tensors, independent of external archives."""

import numpy as np
import pytest
import torch

from molzoo.general_ff import assets, readout, vdw, weights


@pytest.fixture(scope="module")
def archive():
    """Synthetic FP64 tensors use the release's layouts and nontrivial context."""
    rng = np.random.default_rng(133)
    shards = {}

    def draw(*shape):
        return rng.normal(0, 0.05, shape)

    def linear(group, name, outputs, inputs=None, bias=True):
        stem = shards.setdefault(group + ".npz", {})
        stem[name + ".weight"] = 1 + draw(outputs) if inputs is None else draw(outputs, inputs)
        if bias:
            stem[name + ".bias"] = draw(outputs)

    for z in (1, 6, 8):
        shards[f"z{z}.npz"] = {weights.NODE: draw(256, 1)}
    linear("core", "core.encoder.node", 256, 12)
    for n in range(4):
        linear("core", f"core.encoder.norm.{n}", 256)
        linear("core", f"core.encoder.message.{n}", 256, 262)
        linear("core", f"core.encoder.mix.{n}", 256, 512)
    linear("core", "core.encoder.final", 256)
    linear("core", "core.flow.0", 256, 518)
    linear("core", "core.flow.2", 1, 256, False)
    for n in range(2):
        linear("context", f"layers.{n}.send", 128, 260)
        linear("context", f"layers.{n}.receive", 256, 256, False)
    linear("sites", "sites.0", 256, 256)
    for key, count in (("dipole", 2), ("quadrupole", 3)):
        linear(key, "sites.2", count, 256)
        shards[key + ".npz"]["scales"] = draw(count)
    for variant, width in (("physical", 256), ("shared", 512)):
        shards[f"{variant}_shape.npz"] = dict(
            pcs=draw(width, 32), center=draw(width), cosine=draw(532), length=draw(396)
        )
        for motion in ("local", "all"):
            coefficients = draw(7, 58)
            if motion == "local":
                coefficients[4:] = 0.0
            shards[f"{variant}_{motion}.npz"] = {motion: coefficients.ravel()}
    return shards


@pytest.fixture
def loaded(archive, monkeypatch):
    requested = []

    def load(_folder, keys):
        result = {key: archive[key] for key in keys}
        requested.append(set(result))
        return result

    monkeypatch.setattr(weights, "load_shards", load)
    return requested


@pytest.fixture
def local_models(loaded, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(140)
        early, late = readout.Readout(), readout.Readout()
    for net in (early, late):
        net.eval().requires_grad_(False)
    settings = {
        name: dict(adjust_sigma=name == "opls-aa", fold="slopes", thermal=0.6)
        for name in ("gaff2", "opls-aa")
    }
    heads = {"spice": readout.Heads(early), "joint": readout.Heads(early, late, 0.25)}
    tables = vdw.INITIAL.copy(), vdw.INITIAL.copy(), dict.fromkeys(vdw.NAMES, 1)
    monkeypatch.setattr(assets.Models, "pair_tables", tables)
    monkeypatch.setattr(assets.Models, "head", lambda _, key: (heads[key], settings, key))
    return loaded
