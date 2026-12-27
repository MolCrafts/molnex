"""Check the compact training loss against explicit residuals on MolPy geometries."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from molzoo.general_ff import chemistry, graph, packing, physics, readout, training, vdw


def labels(smiles, frames):
    mol = chemistry.prepare(smiles)[1]
    rng = np.random.default_rng(12)
    state = np.column_stack((np.zeros(mol.n_atoms), rng.normal(size=(mol.n_atoms, 512))))
    g = graph.build(mol, state, vdw.INITIAL)
    base = chemistry.coordinates(mol, seed=140)
    x = base + rng.normal(0, 0.02, (frames, *base.shape))
    e = rng.normal(size=frames)
    f = rng.normal(0, 0.05, x.shape)
    f[0] += 20.0  # An outlier must be excluded in both the Gram and the energy design.
    return g, x, e, f


def explicit(model, cases):
    force, relative, raw = [], [], []
    for g, x, e, f in cases:
        x, e, f = x[1:], e[1:], f[1:]
        inputs = packing.single(g.inputs(), torch.float64)
        terms, activations = model(*inputs)
        c = readout.vector(terms)
        u, d = physics.design(g, x)
        fixed, nonbonded = physics.nonbonded(g, x)
        de = torch.from_numpy(u) @ c + torch.from_numpy(fixed.sum(1) - e)
        df = torch.from_numpy(d) @ c + torch.from_numpy(nonbonded - f)
        force.append(df.square().mean())
        relative.append((de - de.mean()).square().mean())
        raw.append(activations)
        # Also compare to direct energies with the force field's additive constants.
        parts, prediction = physics.evaluate(g, x, c.detach().numpy())
        np.testing.assert_allclose(prediction - f, df.detach().numpy(), atol=2e-10)
        np.testing.assert_allclose(
            physics.centered(parts.sum(1) - e),
            physics.centered(de.detach().numpy()),
            atol=2e-10,
        )
    reg = sum(torch.cat(a).square().mean() for a in zip(*raw, strict=True))
    force, relative = torch.stack(force), torch.stack(relative)
    score = ((force + 1.55 * relative + 25).sqrt() - 5).mean() + 0.04 * reg
    return score, force, relative, reg


@pytest.mark.parametrize(
    "dtype,precision",
    [(torch.float32, np.float32), (torch.float32, np.float64), (torch.float64, np.float64)],
)
def test_packed_loss_and_derivatives_match_explicit_residuals(dtype, precision):
    cases = [labels("[H][H]", 6), labels("CC(=O)NC", 9), labels("O", 7)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        net = readout.Readout(width=16, dtype=dtype)
        ref = readout.Readout(width=16, dtype=torch.float64)
    ref.load_state_dict(net.state_dict())
    db = training.Records(training.sample(*case, dtype=precision) for case in cases)
    for item in db.samples:
        np.testing.assert_array_equal(item.keep, np.arange(len(item.keep)) > 0)
    assert training.blocks(db, 2) == [[0, 2], [1]]
    batch = training.Batch(db, range(3), dtype=dtype)
    selector, gram, energy = batch.stats
    assert isinstance(gram, torch.Tensor)
    assert batch.inputs[0].dtype == dtype
    assert (
        gram.dtype == energy.dtype == (torch.float32 if precision == np.float32 else torch.float64)
    )
    torch.testing.assert_close(gram, gram.mT, atol=0, rtol=0)
    assert batch.atoms == sum(len(case[0].z) for case in cases)
    c, _ = training.predictions(net, batch.inputs, selector)
    for i, (g, x, *_rest) in enumerate(cases):
        assert c[i, g.width] == 1 and not c[i, g.width + 1 :].any()
        assert not gram[i, g.width + 1 :].any() and not energy[i, len(x) - 1 :].any()
    pred = training.Loss(net)(batch.inputs, *batch.stats)
    truth = explicit(ref, cases)
    tol = 4e-5 if dtype == torch.float32 else 2e-12
    for a, b in zip(pred, truth, strict=True):
        torch.testing.assert_close(a.double(), b, rtol=tol, atol=tol)
    for actual, expected in zip(derivatives(pred[0], net), derivatives(truth[0], ref), strict=True):
        delta = (actual.double() - expected).norm()
        assert delta / expected.norm() < tol


def derivatives(value, net):
    first = torch.autograd.grad(value, tuple(net.parameters()), create_graph=True)
    directional = sum((t.sum() for t in first[1:]), first[0].sum())
    second = torch.autograd.grad(directional, tuple(net.parameters()))
    return [torch.cat([g.detach().ravel() for g in gradients]) for gradients in (first, second)]


def test_empty_families_have_zero_penalty_and_finite_gradient():
    case = labels("[H][H]", 6)
    batch = training.Batch(training.Records([training.sample(*case)]), [0])
    net = readout.Readout(width=4)
    objective, _, _, penalty = training.Loss(net)(batch.inputs, *batch.stats)
    raw_bond = net(*batch.inputs)[1][0]
    torch.testing.assert_close(penalty, raw_bond.square().mean())
    objective.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_bad_training_inputs_are_rejected():
    g, x, e, f = labels("O", 6)
    with pytest.raises(ValueError, match="Too few"):
        training.sample(g, x[:5], e[:5], f[:5])
    with pytest.raises(ValueError, match="labels"):
        training.sample(g, x, e[:, None], f)
    with pytest.raises(ValueError, match="settings"):
        training.Loss(readout.Readout(width=4), weight=-1)
    sample = training.sample(g, x, e, f)
    for bad in (
        replace(sample, upper=sample.upper[:-1]),
        replace(sample, upper=sample.upper * np.nan),
    ):
        with pytest.raises(ValueError, match="training matrices"):
            training.Batch(training.Records([bad]), [0])
    with pytest.raises(ValueError, match="metadata"):
        training.Batch(training.Records([replace(sample, energy=sample.energy[:, :-1])]), [0])
    with pytest.raises(ValueError, match="batch ids"):
        training.Batch(training.Records([sample]), [-1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grouped_gram_matches_full_training_without_padding_cost(dtype):
    cases = [labels(t, 6) for t in ("O", "[H][H]", "CCO", "CC(=O)NC", "O")]
    db = training.Records(training.sample(*case, dtype=np.float64) for case in cases)
    ids = training.blocks(db, 5)[0]
    full = training.Batch(db, ids, dtype=dtype)
    grouped = training.Batch(db, ids, dtype=dtype, gram_block_size=2)
    assert grouped.size < full.size
    assert [len(t) for t in grouped.stats[1]] == [2, 2, 1]
    model = readout.Readout(width=8, dtype=dtype)
    loss = training.Loss(model)
    a = loss(full.inputs, *full.stats)
    b = loss(grouped.inputs, *grouped.stats)
    for left, right in zip(a, b, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-13, atol=1e-13)
    for left, right in zip(derivatives(a[0], model), derivatives(b[0], model), strict=True):
        torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-11)
    with pytest.raises(ValueError, match="Gram block size"):
        training.Batch(db, ids, gram_block_size=0)


def test_chunked_design_filters_globally_and_centers_across_all_frames(monkeypatch):
    g, x, e, f = labels("CC(=O)NC", 23)
    e[:9] += 100.0
    f[14] += 20.0
    reference = training.sample(g, x, e, f, dtype=np.float64)
    sizes = []
    before = physics.design

    def inspect(*args, storage, **kwargs):
        sizes.append(storage.nbytes)
        return before(*args, storage=storage, **kwargs)

    monkeypatch.setattr(physics, "design", inspect)
    row = x[0].nbytes * (g.width + 1)
    limit = max(row, physics.workspace_bytes_per_frame(g))
    chunked = training.sample(g, x, e, f, dtype=np.float64, max_design_bytes=4 * limit)
    assert sizes == [4 * row] * 5 + [row]
    np.testing.assert_array_equal(chunked.keep, reference.keep)
    np.testing.assert_allclose(chunked.upper, reference.upper, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(chunked.energy, reference.energy, rtol=1e-12, atol=1e-12)
    assert np.abs(chunked.energy.mean(0)).max() < 1e-12
    with pytest.raises(ValueError, match="design budget"):
        training.sample(g, x, e, f, max_design_bytes=0)


def test_symmetric_molecule_bounds_geometry_scratch_even_with_few_coefficients(monkeypatch):
    g, x, e, f = labels("c1ccccc1", 10)
    row = x[0].nbytes * (g.width + 1)
    geometry = physics.workspace_bytes_per_frame(g)
    assert geometry > 2 * row
    lengths = []
    before = physics.design

    def inspect(graph, coords, *, storage):
        lengths.append(len(coords))
        return before(graph, coords, storage=storage)

    monkeypatch.setattr(physics, "design", inspect)
    training.sample(g, x, e, f, max_design_bytes=geometry * 2)
    assert lengths == [2, 2, 2, 2, 1]
