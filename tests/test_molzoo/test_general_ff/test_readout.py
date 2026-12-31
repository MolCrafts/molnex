"""Mixed readouts share the primary forward while preserving graph-local coefficients."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from molzoo.general_ff import bond_moments, chemistry, graph, packing, readout, vdw


def build(text):
    mol = chemistry.prepare(text)[1]
    h = np.random.default_rng(13).normal(size=(mol.n_atoms, 513))
    h[:, 0] = 0.0
    return graph.build(mol, h, vdw.INITIAL)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batched", [False, True])
def test_mixed_readouts_and_forward_count(dtype, batched):
    graphs = [build(t) for t in ("[H][H]", "O", "CC(=O)N", "C=CC", "c1ccccc1")]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(144)
        primary, late = (readout.Readout(width=16, dtype=dtype) for _ in range(2))
    heads = {"base": readout.Heads(primary), "joint": readout.Heads(primary, late, 0.25)}
    with (
        patch.object(primary, "forward", wraps=primary.forward) as first,
        patch.object(late, "forward", wraps=late.forward) as second,
    ):
        predicted = readout.predict_many(heads, graphs, batched=batched)
    assert first.call_count == second.call_count == (1 if batched else len(graphs))
    with torch.no_grad():
        for i, g in enumerate(graphs):
            a, b = [
                readout.vector(net(*packing.single(g.inputs(), dtype))[0]).double()
                for net in (primary, late)
            ]
            tol = 2e-6 if dtype == torch.float32 else 1e-12
            for name, wanted in (("base", a), ("joint", b.lerp(a, 0.25))):
                val = predicted[name][i]
                assert val.shape == (g.width,)
                if batched:
                    np.testing.assert_allclose(val, wanted.numpy(), rtol=tol, atol=tol)
                else:
                    np.testing.assert_array_equal(val, wanted.numpy())


def test_reverse_paths_and_bonds_are_equivalent():
    g = build("CC(=O)NC")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(137)
        net = readout.Readout(width=8, dtype=torch.float64)
    heads = readout.Heads(net)
    original = readout.predict(heads, [g])[0]
    g.bond.inputs = g.bond.inputs[:, [1, 0]]
    g.angle.inputs = g.angle.inputs[:, [0, 2, 1]]
    g.proper.inputs = g.proper.inputs[:, [1, 0, 4, 3, 2]]
    g.improper.inputs = g.improper.inputs[:, [0, 1, 3, 2]]
    np.testing.assert_allclose(readout.predict(heads, [g])[0], original, rtol=1e-14, atol=1e-14)


def test_mixture_precision_and_weights():
    a, b = readout.Readout(width=4), readout.Readout(width=4, dtype=torch.float64)
    with pytest.raises(ValueError, match="precision"):
        readout.predict(readout.Heads(a, b, 0.25), [build("O")])
    with pytest.raises(ValueError, match="mixture"):
        readout.Heads(a, b, -0.1)
    with pytest.raises(ValueError, match="mixture"):
        readout.Heads(a, primary_fraction=0.25)


@pytest.mark.parametrize("batched", [False, True])
def test_cpu_readouts_ignore_ambient_device_and_autocast(batched):
    graphs = [build("CCO"), build("CC(=O)N")]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(144)
        heads = readout.Heads(readout.Readout(width=16))
        moments = bond_moments.Moments().float()
    expected = readout.predict(heads, graphs, batched=batched)
    stats = moments.estimate(graphs[0])
    enabled = torch.is_autocast_enabled("cpu")
    with torch.device("meta"), torch.autocast("cpu", dtype=torch.bfloat16):
        actual = readout.predict(heads, graphs, batched=batched)
        np.testing.assert_array_equal(moments.estimate(graphs[0]), stats)
        assert torch.is_autocast_enabled("cpu")
    assert torch.is_autocast_enabled("cpu") == enabled
    for result, exact in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, exact)


def test_reduced_cpu_matmul_rejected_only_for_float32():
    g = build("CCO")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(144)
        heads = readout.Heads(readout.Readout(width=16))
        double = readout.Heads(readout.Readout(width=16, dtype=torch.float64))
        moments = bond_moments.Moments().float()
    exact = readout.predict(double, [g])
    matmul = getattr(torch.backends.mkldnn, "matmul", None)
    assert matmul is not None
    previous = matmul.fp32_precision
    try:
        matmul.fp32_precision = "bf16"
        with pytest.raises(ValueError, match="highest CPU matmul precision"):
            readout.predict(heads, [g])
        with pytest.raises(ValueError, match="highest CPU matmul precision"):
            moments.estimate(g)
        np.testing.assert_array_equal(readout.predict(double, [g]), exact)
        assert matmul.fp32_precision == "bf16"
    finally:
        matmul.fp32_precision = previous
