"""FP64 representative evaluation on MolPy graphs with small synthetic weights."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import symmetry
import torch

from molzoo.general_ff import chemistry, compiler, encoder, packing, schedule, vdw
from molzoo.general_ff.validation import ELEMENTS

CUBANE = "C12C3C4C1C5C2C3C45"
ASYMMETRIC = "Fc1cc(Cl)c(F)c(C#N)c1Br"


@pytest.fixture(scope="module")
def net():
    rng = torch.Generator().manual_seed(137)
    state = {}

    def affine(name, size, bias=True):
        def draw(shape):
            return torch.randn(shape, generator=rng, dtype=torch.float64) * 0.04

        state[name + ".weight"] = draw(size) + (1 if len(size) == 1 else 0)
        if bias:
            state[name + ".bias"] = draw((size[0],))

    affine("core.encoder.node", (256, 24))
    for i in range(4):
        affine(f"core.encoder.norm.{i}", (256,))
        affine(f"core.encoder.message.{i}", (256, 262))
        affine(f"core.encoder.mix.{i}", (256, 512))
    affine("core.encoder.final", (256,))
    for i in range(2):
        affine(f"layers.{i}.send", (128, 260))
        affine(f"layers.{i}.receive", (256, 256), False)
    affine("core.flow.0", (256, 518))
    affine("core.flow.2", (1, 256), False)
    return encoder.PointEncoder(ELEMENTS, state)


def packed(*texts):
    mols = [chemistry.prepare(text)[1] for text in texts]
    return packing.atoms(mols, [chemistry.features(mol) for mol in mols], ELEMENTS)


@pytest.mark.parametrize("batched", [False, True])
def test_equivalence_and_physical_bond_reversal(net, batched):
    g = packed(CUBANE, "CCO", "[H][H]", "C1CCCCC1", "C=C", "c1ccccc1")
    reverse = replace(g, left=g.right, right=g.left, source=g.target, target=g.source)
    reduced = symmetry.Reduced(net)
    expected = net(g, batched=batched)
    for batch in (g, reverse):
        result = reduced(batch, batched=batched)
        torch.testing.assert_close(result, expected, atol=1e-12, rtol=0)
        for values in result.split(g.sizes):
            assert abs(float(values[:, 0].sum())) < 1e-12
    info = reduced.stats()
    assert info["reduced_blocks"] == info["blocks"] == 2
    assert info["graphs"] == 2 * len(g.sizes)
    assert info["encoded_atoms"] == 2 * g.equivalent.unique().numel() < info["atoms"]
    assert info["message_edges"] < info["directed_edges"] == 4 * len(g.edge)
    assert info["transfer_bonds"] < info["bonds"] == 2 * len(g.edge)
    reduced.reset()
    assert not any(reduced.stats().values())
    assert info["blocks"] == 2


@pytest.mark.parametrize("batched", [False, True])
def test_low_savings_fall_back_to_requested_schedule(net, batched):
    reduced = symmetry.Reduced(net)
    for text in ("CCO", ASYMMETRIC):
        g = packed(text)
        assert torch.equal(reduced(g, batched=batched), net(g, batched=batched))
    info = reduced.stats()
    assert info["small_blocks"] == info["low_symmetry_blocks"] == 1
    assert info["atoms"] == info["encoded_atoms"]
    assert info["bonds"] == info["transfer_bonds"]
    assert info["directed_edges"] == info["message_edges"]


@pytest.mark.parametrize("field", ["node", "edge", "degree", "cues"])
def test_inconsistent_member_features_prevent_reduction(net, field):
    g = packed(CUBANE)
    getattr(g, field)[0, 0] += 1.0
    reduced = symmetry.Reduced(net)
    assert torch.equal(reduced(g), net(g))
    assert reduced.stats()["incompatible_blocks"] == 1


def test_compiler_graphs_reuse_model_and_keep_physical_paths(net):
    texts = ["CCO", CUBANE, ASYMMETRIC]
    block = [schedule.Source(s, chemistry.prepare(s)[1]) for s in texts]
    reduced = symmetry.Reduced(net)
    assert (net.size, net.elements) == (reduced.size, reduced.elements)
    base = compiler._graphs(block, net, vdw.INITIAL, 1024, False)
    actual = compiler._graphs(block, reduced, vdw.INITIAL, 1024, False)
    assert reduced.stats()["reduced_blocks"] == 1
    for reference, g in zip(base, actual, strict=True):
        np.testing.assert_array_equal(reference.proper.index, g.proper.index)
        np.testing.assert_array_equal(reference.pairs, g.pairs)
        np.testing.assert_allclose(reference.vertex, g.vertex, atol=1e-12, rtol=0)
        np.testing.assert_allclose(reference.charge, g.charge, atol=1e-12, rtol=0)


@pytest.fixture(scope="module")
def release():
    root = os.getenv("MOLNEX_PRETEST_RELEASE")
    if not root:
        pytest.skip("Set MOLNEX_PRETEST_RELEASE for real-weight regression")
    from molzoo.general_ff import assets

    assets.verify(Path(root))
    return Path(root)


@pytest.mark.parametrize("batched", [False, True])
def test_experimental_session(release, batched):
    from molzoo.general_ff import Parameterizer, Target, render

    texts = {"small": "CCO", "cage": CUBANE}
    request = dict(templates=texts)
    targets = (Target(), Target("joint"))
    base = Parameterizer(release, batched=batched)
    trial = symmetry.parameterizer(release, batched=batched)
    expected = base.build_many(request, targets)
    actual = trial.build_many(request, targets)
    for key in targets:
        render.PreparedTable(actual[key])
        assert actual[key].pop("experimental") is True
        assert actual[key].pop("encoder_schedule") == "molpy-representatives"
        for name in texts:
            left, right = (v[key]["templates"][name].pop("charge_e") for v in (expected, actual))
            np.testing.assert_allclose(left, right, rtol=0, atol=1e-12)
        assert actual[key] == expected[key]
    assert trial.build(dict(templates={"probe": "CBr"}))["experimental"]
    assert base.build(request) == Parameterizer(release, batched=batched).build(request)


@pytest.fixture(scope="module")
def real_graphs(release):
    from molzoo.general_ff import assets
    from pretest import panel, study

    root = os.getenv("MOLNEX_PRETEST_RUNTIME")
    if not root:
        pytest.skip("Set MOLNEX_PRETEST_RUNTIME for registered input-order checks")
    items, proof = panel.select(Path(root))
    assert proof["selection_sha256"] == study.PANEL
    sources, elements = compiler._prepare(
        {f"m{i:04d}": it.row["smiles"] for i, it in enumerate(items)}
    )
    assert len(sources) == 214
    models = assets.Models(release)
    return sources, models.encoder(elements), models


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    "limit,order",
    [
        (1024, "registered"),
        (1024, "reverse"),
        (1024, "shuffle"),
        (128, "shuffle"),
        (512, "shuffle"),
        (2048, "shuffle"),
        (8192, "shuffle"),
    ],
)
def test_real_rounding_boundary(real_graphs, batched, limit, order):
    """Stress different GEMM tail rows, reordering molecules without accessing labels."""
    from molzoo.general_ff import readout

    sources, base, models = real_graphs
    trial = symmetry.Reduced(base)
    if order == "reverse":
        sources = sources[::-1]
    if order == "shuffle":
        permutation = np.random.default_rng(137 + limit).permutation(len(sources))
        sources = [sources[i] for i in permutation]
    heads = {k: models.head(k)[0] for k in ("spice", "joint")}
    for block in schedule.blocks(sources, limit):
        graphs = [
            compiler._graphs(block, net, models.pair_tables[0], limit, batched)
            for net in (base, trial)
        ]
        before, after = [readout.predict_many(heads, gs, batched=batched) for gs in graphs]
        for j, (g, v) in enumerate(zip(*graphs, strict=True)):
            np.testing.assert_allclose(g.charge, v.charge, atol=1e-10, rtol=0)
            np.testing.assert_array_equal(g.vertex.astype(np.float32), v.vertex.astype(np.float32))
            for name in heads:
                np.testing.assert_array_equal(before[name][j], after[name][j])
    assert trial.stats()["graphs"] == 214
