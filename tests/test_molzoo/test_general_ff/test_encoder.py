"""Reference arithmetic for the residual graph encoder and topology-only block iterator."""

import pytest
import torch
from torch.nn import functional as F

from molzoo.general_ff import chemistry, encoder, packing


def test_pre_norm_mixes_normalized_features_and_keeps_raw_residual():
    mol = chemistry.prepare("CCO")[1]
    batch = packing.atoms([mol], [chemistry.features(mol)], (1, 6, 8))
    random = torch.Generator().manual_seed(137)

    def draw(*size):
        return torch.randn(size, dtype=torch.float64, generator=random) * 0.1

    layer = encoder.Layer(
        encoder.Affine(1 + draw(256), draw(256)),
        encoder.Affine(draw(256, 262), draw(256)),
        encoder.Affine(draw(256, 512), draw(256)),
    )
    h = draw(mol.n_atoms, 256)
    both = torch.cat((batch.edge, batch.edge))
    y = F.layer_norm(h, (256,), layer.norm.weight, layer.norm.bias)
    messages = F.silu(layer.message(torch.cat((y[batch.source], both), dim=1)))
    mean = torch.zeros_like(y).index_add(0, batch.target, messages) / batch.degree
    expected = h + F.silu(layer.mix(torch.cat((y, mean), dim=1)))
    torch.testing.assert_close(layer.update(h, batch, both), expected, rtol=0, atol=0)
    torch.testing.assert_close(layer.update(h, batch, None), expected, rtol=1e-12, atol=1e-12)


def test_input_order_capacity_and_shared_features(monkeypatch):
    mols = [chemistry.prepare(t)[1] for t in ("[H][H]", "O", "CCO", "[H][H]")]
    features = [chemistry.features(m) for m in mols]
    monkeypatch.setattr(chemistry, "features", lambda *_: pytest.fail("Redundant perception"))
    sizes = []

    class Stub(encoder.PointEncoder):
        def __init__(self):
            self.elements = (1, 6, 8)

        def __call__(self, g, *, batched=False):
            assert not batched
            sizes.append(g.sizes)
            return torch.zeros((len(g.node), 513), dtype=torch.float64)

    values = list(encoder.encode(Stub(), iter(mols), 5, features=iter(features)))
    assert sizes == [(2, 3), (9,), (2,)]
    assert [a.shape for a in values] == [(n, 513) for n in (2, 3, 9, 2)]
    assert all(a.flags.owndata for a in values)
    with pytest.raises(ValueError, match="atom limit"):
        list(encoder.encode(Stub(), [], 0))
    with pytest.raises(ValueError, match="shorter"):
        list(encoder.encode(Stub(), mols, features=features[:-1]))
