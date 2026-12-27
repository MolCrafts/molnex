"""Exercise every compact mode without depending on an external research kit."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from molzoo.general_ff import chemistry, encoder, weights
from molzoo.general_ff.electrostatics.inference import Inference
from molzoo.general_ff.electrostatics.spec import MODES, WIDTHS, Mode


def test_static_modes_use_one_backbone_and_keep_effective_charges_separate(loaded, tmp_path):
    elements = [1, 6, 8]
    net = Inference(tmp_path, elements, MODES)
    assert loaded == [{key for mode in MODES for key in mode.shards(elements)}]
    mols = [chemistry.prepare(t)[1] for t in ("CCO", "[H][H]", "O")]
    features = [chemistry.features(m, ring_basis="minimum") for m in mols]
    with (
        patch.object(net.net, "local_state", wraps=net.net.local_state) as local,
        patch.object(net.net, "context_state", wraps=net.net.context_state) as context,
    ):
        exact = net.predict(mols, features)
    assert local.call_count == context.call_count == 1
    fast = net.predict(mols, features, batched=True)
    classical = weights.load_encoder(tmp_path, elements)
    states = list(encoder.encode(classical, mols, features=features))
    bare = exact[Mode("physical")]
    assert not np.allclose(exact[Mode()][0], bare[0])
    for mode in MODES:
        for i, a in enumerate(exact[mode]):
            w = WIDTHS[mode.rank]
            dim = (512 if mode.variant == "shared" else 256) if mode.responsive else 0
            assert a.shape == (mols[i].n_atoms, 1 + w + dim)
            np.testing.assert_allclose(a, fast[mode][i], atol=1e-12, rtol=1e-12)
            assert abs(a[:, 0].sum()) < 1e-12
            expected = states[i][:, :1] if mode.variant == "effective" else bare[i]
            np.testing.assert_array_equal(a[:, :1], expected)
            if mode.responsive:
                np.testing.assert_array_equal(a[:, 1 + w :], states[i][:, 1 : 1 + dim])
                np.testing.assert_array_equal(a[:, : 1 + w], exact[Mode("physical", mode.rank)][i])
                rules = net.rules(mode)
                assert rules[mode.motion].shape == (406,) and rules["pcs"].shape == (dim, 32)
                with pytest.raises(ValueError, match="read-only"):
                    rules["center"][0] = 123
            else:
                assert net.rules(mode) == {}


@pytest.mark.parametrize("mode", MODES, ids=lambda m: m.key)
def test_independent_modes_load_only_requested_shards(loaded, mode, tmp_path):
    elements = [1, 8]
    mol = chemistry.prepare("O")[1]
    f = chemistry.features(mol, ring_basis="minimum")
    single = Inference(tmp_path, elements, (mode,))
    assert loaded == [set(mode.shards(elements))]
    together = Inference(tmp_path, elements, MODES)
    a = single.predict([mol], [f])[mode][0]
    b = together.predict([mol], [f])[mode][0]
    np.testing.assert_array_equal(a, b)
    approx = single.predict([mol], [f], batched=True)[mode][0]
    np.testing.assert_allclose(approx, a, atol=1e-12, rtol=1e-12)
    assert single.net.size == 933632 + len(elements) * 256 + 197888 * ("context.npz" in loaded[0])
    if mode.rank == 0:
        assert single.sites is None


def test_encoder_parameter_selection_never_consumes_rng(loaded, tmp_path):
    state = torch.get_rng_state().clone()
    net = weights.load_encoder(tmp_path, [8, 6, 1, 1, 6])
    assert net.elements == (1, 6, 8)
    assert loaded == [set(Mode().shards([1, 6, 8]))]
    torch.testing.assert_close(torch.get_rng_state(), state, rtol=0, atol=0)
