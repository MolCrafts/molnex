"""Checks for exact endpoint routing and element-specific, rank-0 export."""

from __future__ import annotations

import importlib
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from packed import packed_graph, sha
from predict import load_model, predict
from reference import ELEMENTS, VERSION
from routed.check_message import independent, permutation
from routed.effective_loss import WEIGHTS, objective
from routed.message import Effective, element_set
from routed.shards import materialize, read, split
from train import atomic_save, fingerprint, save_json


def chain(atoms, charge):
    n = len(atoms)
    rng = torch.Generator().manual_seed(17)
    z = torch.tensor(atoms)
    node = torch.zeros(n, 24, dtype=torch.double)
    node[torch.arange(n), [ELEMENTS.index(v) for v in atoms]] = 1
    node[0, 12] = charge
    edges = torch.zeros(n - 1, 6, dtype=torch.double)
    edges[:, 0] = 1
    pairs = torch.arange(n - 1)[:, None] + torch.tensor([0, 1])[None, :]
    g = packed_graph(node, edges, pairs, node[:, 12], torch.arange(n))
    g.update(z=z, x=torch.randn(n, 3, dtype=torch.double, generator=rng))
    g["x"] -= g["x"].mean(0)
    g["q"] = g["formal"] * 0.9 + charge * 0.1 / n
    g["pop"] = (g["z"] - g["q"])[:, None]
    g["width"] = torch.full_like(g["pop"], 0.5)
    g["mu"] = torch.randn((n, 3), generator=rng, dtype=torch.double) * 0.01
    g["theta"] = torch.randn((n, 3, 3), generator=rng, dtype=torch.double) * 0.01
    return g


def mixed(a, b):
    offset = len(a["z"])
    out = {k: torch.cat((a[k], b[k] + (offset if k in ("pairs", "equivalent") else 0))) for k in a}
    n = torch.tensor([offset, len(b["z"])])
    out.update(
        owner=torch.repeat_interleave(torch.arange(2), n),
        mask=torch.ones(n.sum(), dtype=torch.bool),
        n=n,
    )
    out["probes"] = torch.randn((2, 32, 3), dtype=torch.double) + 3
    return out


def active(arm):
    torch.manual_seed(137)
    model = Effective(arm).double().eval()
    with torch.no_grad():
        for layer in model.layers:
            layer.receive.weight.normal_(0, 0.012)
    return model


@pytest.mark.parametrize("arm", ["b7s", "b7e"])
def test_mixed_gradient_and_scalar_physics(arm):
    model = active(arm)
    a, b = chain([1, 6, 7, 8, 1], 1), chain([1, 6, 15, 17], -1)
    batch = mixed(a, b)
    w = torch.tensor(WEIGHTS, dtype=torch.double)
    loss, stats, q = objective(model, batch, w)
    loss.backward()
    packed = [p.grad.clone() for p in model.layers.parameters()]
    model.zero_grad(set_to_none=True)
    singles = [independent(model, g, batch["probes"][i], w) for i, g in enumerate((a, b))]
    slow = torch.stack([r[0] for r in singles]).mean()
    slow.backward()
    torch.testing.assert_close(loss, slow, atol=1e-10, rtol=0)
    torch.testing.assert_close(stats, torch.stack([r[1] for r in singles]), atol=1e-10, rtol=0)
    torch.testing.assert_close(q, torch.cat([r[2] for r in singles]), atol=1e-11, rtol=0)
    for grad, p in zip(packed, model.layers.parameters(), strict=True):
        torch.testing.assert_close(grad, p.grad, atol=1e-9, rtol=1e-9)
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(p.grad is None for p in model.flow.parameters())
    assert permutation(model, a) < 1e-11
    fake = dict(batch, net=torch.tensor([-3, 4]), x=batch["x"] + 30, q=10 * batch["q"])
    torch.testing.assert_close(model(fake), q, atol=1e-12, rtol=0)
    torch.testing.assert_close(model(batch, grouped=True), q, atol=1e-12, rtol=0)
    for graph in (a, b):
        assert float((model(graph).sum() - graph["formal"].sum()).detach().abs()) < 1e-11


def test_shared_and_routed_initial_state_are_identical():
    parent = active("b7s")
    weights = parent.state_dict()
    a = Effective.start("b7s", weights, 137)
    b = Effective.start("b7e", weights, 137)
    x = chain(ELEMENTS, 1)
    torch.testing.assert_close(a(x), b(x), rtol=0, atol=1e-13)
    for i in range(len(ELEMENTS)):
        for shared, assigned in zip(a.layers, b.layers, strict=True):
            for p, q in zip(shared.block(0), assigned.block(i), strict=True):
                assert torch.equal(p, q)
    with torch.no_grad():
        a.flow[0].weight[0, 0] += 1e-6
    with pytest.raises(ValueError, match="Frozen"):
        a.assert_parent(weights)


@pytest.mark.parametrize("elements", [[], [6, 6], [1, 31], [True, 6], [1, 6.0]])
def test_bad_subnetwork_request(elements):
    with pytest.raises(ValueError):
        element_set(elements)


def export_checkpoint(path, model):
    path.mkdir()
    header = dict(
        labels=VERSION,
        target="effective",
        arm=model.arm,
        key=fingerprint({"test": model.arm}),
        step=1,
        parent="a" * 64,
    )
    weights = path / "model.pt"
    atomic_save(dict(**header, elements=model.elements, weights=model.state_dict()), weights)
    save_json(dict(**header, weights_sha256=sha(weights)), path / "complete.json")
    return weights


@pytest.mark.parametrize("arm,retained", [("b7e", 1726208), ("b7s", 1132544)])
def test_sparse_load_without_source_or_missing_shards(tmp_path, arm, retained):
    net = active(arm)
    g = chain([1, 6, 7, 8, 1], 0)
    full = export_checkpoint(tmp_path / "full", net)
    path = tmp_path / "parts"
    split(full, path)
    shutil.rmtree(full.parent)
    for z in set(ELEMENTS) - {1, 6, 7, 8}:
        (path / f"z{z}.pt").unlink()
    dest = tmp_path / "sub"
    info = materialize(path, [8, 7, 6, 1], dest)
    assert info["retained"] == retained
    assert set(info["used"]) == {"shared.pt", "z1.pt", "z6.pt", "z7.pt", "z8.pt"}
    assert info["active_bytes"] < info["total_bytes"]
    if arm == "b7e":
        assert info["active_bytes"] < 0.54 * info["total_bytes"]
    reduced, tag = load_model(dest / "model.pt")
    assert tag == arm
    q, aux = predict(reduced, g, g["x"], "direct")
    assert aux is None
    torch.testing.assert_close(net(g), q, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="Unsupported"):
        predict(reduced, g, g["x"], "project_body")
    with pytest.raises(ValueError, match="Missing element"):
        reduced(chain([1, 5], 0))
    with pytest.raises(ValueError, match="weight shard"):
        read(path, [1, 5])
    (path / "z7.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="weight shard"):
        read(path, [1, 7])
    (path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        read(path, [1])


def test_singlet_and_all_elements(tmp_path):
    net = active("b7e")
    path = tmp_path / "parts"
    split(export_checkpoint(tmp_path / "src", net), path)
    for species in [(6,), (1, 7), ELEMENTS]:
        model, _ = read(path, species)
        graph = chain(species * 2, 0)
        torch.testing.assert_close(net(graph), model(graph), rtol=0, atol=1e-11)
    with pytest.raises(FileExistsError):
        materialize(path, [6], Path(tmp_path))


@pytest.fixture
def evaluation(monkeypatch):
    import packed

    monkeypatch.syspath_prepend(str(Path(packed.__file__).parent / "scaling"))
    return (
        importlib.import_module("routed.route_report"),
        importlib.import_module("routed.verify_routes"),
    )


@pytest.mark.parametrize(
    ("element", "shared", "comparison", "choice"),
    [
        (True, True, True, "b7e"),
        (True, True, False, "b7s"),
        (True, False, False, "b7e"),
        (False, True, True, "b7s"),
        (False, False, True, "b5all_direct"),
    ],
)
def test_frozen_preference(evaluation, element, shared, comparison, choice):
    report, _ = evaluation
    tests = {
        "b7e-minus-b5all_direct": element,
        "b7s-minus-b5all_direct": shared,
        "b7e-minus-b7s": comparison,
    }
    pairs = {
        k: dict(replicates=4096, upper=[-0.5, -0.1 if v else 0.0, 1.0]) for k, v in tests.items()
    }
    groups = {"all": dict(molecules=288, paired=pairs)}
    assert report.verdict(groups) == dict(decisions=tests, preferred_direct=choice)
    groups["all"]["molecules"] -= 1
    with pytest.raises(ValueError, match="primary"):
        report.verdict(groups)
    groups["all"]["molecules"] += 1
    pairs["b7e-minus-b7s"]["upper"][0] = float("nan")
    with pytest.raises(ValueError, match="registered"):
        report.verdict(groups)


def test_intervals_from_unsorted_scaffolds(evaluation):
    from report import paired, summarize

    report, independent = evaluation
    rng = np.random.default_rng(337)
    groups = list("sdfhjupoqc")
    samples = {name: rng.random((len(groups), 5)) for name in report.METHODS}
    rows = [
        dict(group=g, scores={k: v[i] for k, v in samples.items()}) for i, g in enumerate(groups)
    ]
    stats = dict(
        metrics={k: summarize(v) for k, v in samples.items()},
        paired={"b7e-minus-b7s": paired(samples["b7e"] - samples["b7s"], groups)},
    )
    decision = independent.intervals(rows, stats)
    assert decision == independent.intervals(rows[::-1], stats)
    with pytest.raises(ValueError, match="Repeated"):
        independent.intervals(rows + rows[:1], stats)
    stats["paired"]["b7e-minus-b7s"]["upper"][0] += 0.001
    with pytest.raises(AssertionError):
        independent.intervals(rows, stats)


@pytest.mark.parametrize("arm", ["b7e", "b7s"])
def test_batched_subset_ignores_geometry_and_label(tmp_path, arm):
    net = active(arm)
    parts = tmp_path / "parts"
    split(export_checkpoint(tmp_path / "source", net), parts)
    left, right = chain([6, 7, 1, 8], -1), chain([7, 1, 1], 1)
    batch = mixed(left, right)
    reference = torch.cat([net(left), net(right)])
    for field in ("x", "q", "pop", "theta", "mu", "width", "probes"):
        batch[field].fill_(float("nan"))
    for elements in ([6, 7, 8, 1], [6, 7, 8, 1, 16, 14, 17], ELEMENTS):
        model, _ = read(parts, elements)
        for grouped in (False, True):
            values = model(batch, grouped=grouped)
            torch.testing.assert_close(values, reference, rtol=0, atol=1e-11)
            observed = torch.zeros(2, dtype=values.dtype).index_add(0, batch["owner"], values)
            torch.testing.assert_close(observed, values.new_tensor([-1, 1]), rtol=0, atol=1e-11)
